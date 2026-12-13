"""Ours1 admission scheduler for the pinned vLLM 0.34.0 V1 backend."""

from collections import OrderedDict
from dataclasses import replace
import hashlib
import heapq
import json
import logging
import math
import os
from pathlib import Path
import time

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import RequestStatus

from .chain_forecast import StageForecaster
from .decode_clock import DecodeProgressClock
from .qwen3_moe_profile import (
    active_mlp_params_per_layer,
    resident_mlp_params_per_layer,
    verify_tp2_kv_shape,
)
from .v1_policy import MASKED_TOPO_50_WIDTHS, Member, Plan, RequestView, WorkflowPlanner
from .v1_replay import ReplayScheduler


logger = logging.getLogger(__name__)
DEFAULT_FIT = Path(__file__).resolve().parents[2] / "assets" / "OURS1_FIT_MODEL.json"
DEFAULT_ZOMBIE_ONLY = True
DEFAULT_FULL_BATCH_FAST = True
DEFAULT_FAST_TRACK = False
DEFAULT_PROACTIVE_PREEMPTION = False
DEFAULT_KV_BW_WORK = True
DEFAULT_KV_KNEE_CAP = True


class ChainScheduler(ReplayScheduler):
    """Select visible waiting cohorts; leave execution and preemption to V1."""

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        scheduler = vllm_config.scheduler_config
        model = vllm_config.model_config
        if scheduler.async_scheduling is not False or scheduler.policy != "fcfs":
            raise ValueError("Ours1 V1 requires --no-async-scheduling and FCFS")
        parallel = vllm_config.parallel_config
        tp = parallel.tensor_parallel_size
        hf = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
        is_moe = getattr(hf, "model_type", None) == "qwen3_moe"
        if (parallel.data_parallel_size != 1 or parallel.pipeline_parallel_size != 1
                or parallel.world_size != tp or tp not in (1, 2)
                or (tp == 2 and parallel.enable_expert_parallel)):
            raise ValueError("Ours1 V1 supports TP=1 or local TP=2 without EP/PP/DP")
        groups = kv_cache_config.kv_cache_groups
        spec = groups[0].kv_cache_spec if len(groups) == 1 else None
        dense = (
            type(spec) is FullAttentionSpec and spec.sliding_window is None
            and spec.attention_chunk_size is None and not groups[0].host_resident
        )
        if (
            vllm_config.speculative_config is not None
            or vllm_config.kv_transfer_config is not None
            or vllm_config.lora_config is not None
            or vllm_config.cache_config.enable_prefix_caching
            or model.is_encoder_decoder
            or model.is_multimodal_model
            or not dense
        ):
            raise ValueError("Ours1 V1 supports text-only, single-group dense KV without "
                             "prefix caching, speculative decoding, transfer or LoRA")
        if tp == 2:
            verify_tp2_kv_shape(hf, spec)
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        self._workflow_ablation = os.environ.get("OURS1_V1_ABLATION", "full")
        tuning = os.environ.get("OURS1_V1_TUNING")
        if tuning not in (None, "baseline", "zombie", "fast", "zombie_fast"):
            raise ValueError(f"Invalid Ours1 tuning: {tuning!r}")
        kv_bw_default = (
            DEFAULT_KV_BW_WORK
            and tuning != "baseline"
            and self._workflow_ablation != "no_kv_bw_work"
        )
        kv_bw_env = os.environ.get("OURS1_V1_KV_BW_WORK", "1" if kv_bw_default else "0")
        if kv_bw_env not in ("0", "1"):
            raise ValueError("OURS1_V1_KV_BW_WORK must be 0 or 1")
        kv_bw_crossover, kv_parity_tokens = self._derive_kv_bw_params(vllm_config, spec)
        if not (kv_bw_env == "1" and self._workflow_ablation != "no_kv_bw_work"):
            kv_bw_crossover = None
        kv_knee_default = (
            DEFAULT_KV_KNEE_CAP
            and tuning != "baseline"
            and self._workflow_ablation != "no_kv_knee_cap"
        )
        kv_knee_env = os.environ.get("OURS1_V1_KV_KNEE_CAP", "1" if kv_knee_default else "0")
        if kv_knee_env not in ("0", "1"):
            raise ValueError("OURS1_V1_KV_KNEE_CAP must be 0 or 1")
        self._workflow_stage0_kv_cap_blocks = (
            max(1, int(kv_parity_tokens / (2.0 * self.block_size)))
            if kv_knee_env == "1" and self._workflow_ablation != "no_kv_knee_cap"
            and kv_parity_tokens is not None
            else None
        )
        myopic = self._workflow_ablation == "myopic_stage"
        fit = StageForecaster.load(
            Path(os.environ.get("OURS1_FIT_PATH", DEFAULT_FIT)),
            include_future_work=self._workflow_ablation != "no_future_work" and not myopic,
            include_future_critical=self._workflow_ablation != "no_future_critical" and not myopic,
            include_future_credit=self._workflow_ablation != "no_future_credit" and not myopic,
            masked_widths=(
                MASKED_TOPO_50_WIDTHS if self._workflow_ablation == "masked_topo_50" else None
            ),
            kv_bw_crossover=kv_bw_crossover,
        )
        if not fit.records:
            raise ValueError("Ours1 V1 requires a nonempty frozen FIT bank")
        wide_bank = os.environ.get("OURS1_V1_WIDE_BANK", "0")
        if wide_bank not in ("0", "1"):
            raise ValueError("OURS1_V1_WIDE_BANK must be 0 or 1")
        if self._workflow_ablation != "full" and wide_bank == "1":
            raise ValueError("The single-component sweep requires wide banking disabled")
        zombie_only = DEFAULT_ZOMBIE_ONLY if tuning is None else tuning in ("zombie", "zombie_fast")
        self._workflow_full_batch_fast = (
            DEFAULT_FULL_BATCH_FAST if tuning is None else tuning in ("fast", "zombie_fast")
        )
        fast_track_env = os.environ.get("OURS1_V1_FAST_TRACK", "1" if DEFAULT_FAST_TRACK else "0")
        if fast_track_env not in ("0", "1"):
            raise ValueError("OURS1_V1_FAST_TRACK must be 0 or 1")
        self.workflow_planner = WorkflowPlanner(
            fit, wide_hold_seconds=2.0 if wide_bank == "1" else 0.0, ablation=self._workflow_ablation,
            zombie_only=zombie_only, fast_track=fast_track_env == "1",
        )
        self._workflow_plan = Plan(())
        self._workflow_signature = None
        self._workflow_native_free = 0
        self._workflow_allow_preemption = (
            os.environ.get("OURS1_V1_PREEMPTION", "1" if DEFAULT_PROACTIVE_PREEMPTION else "0") == "1"
            and self._workflow_ablation not in ("no_preemption", "no_ft_no_preempt")
        )
        self._workflow_plan_cooldown = 0 if self._workflow_ablation == "no_plan_cooldown" else 15
        self._workflow_last_plan_step = -15
        self._workflow_last_planned_waiting = None
        self._workflow_standby_filtered = False
        self._workflow_last_displacement = -15
        self._workflow_decode_sample = None
        self._workflow_decode_clock = DecodeProgressClock()
        self._workflow_invalid_metadata = set()
        audit_path = os.environ.get("OURS1_V1_SMOKE_AUDIT")
        self._workflow_audit = Path(audit_path) if audit_path else None
        slot_path = os.environ.get("OURS1_V1_SLOT_TRACE")
        self._workflow_slot_trace = Path(slot_path).open("x", buffering=1, encoding="utf-8") if slot_path else None
        self._workflow_audit_dispatched = set()
        tuning_trace = os.environ.get("OURS1_V1_TUNING_TRACE")
        self._workflow_tuning_trace = Path(tuning_trace).open("x", buffering=1) if tuning_trace else None
        self._workflow_proactive_reasons = {}
        self._workflow_full_ineligible = None
        self._workflow_live_waiting = {}
        self._workflow_ordinary_waiting = OrderedDict()
        self._workflow_expiry_heap = []
        logger.info("Ours1 V1 scheduler: %d frozen FIT records, kv_bw_crossover=%s, stage0_kv_cap_blocks=%s, stage0_min_prob=%.2f, sha256=%s",
                    fit.active_fit_record_count,
                    f"{fit.kv_bw_crossover:.1f}" if fit.kv_bw_crossover else "off",
                    self._workflow_stage0_kv_cap_blocks if self._workflow_stage0_kv_cap_blocks is not None else "off",
                    self.workflow_planner.stage0_min_probability,
                    fit.fit_sha256)
        receipt = os.environ.get("OURS1_V1_CONFIG_RECEIPT")
        if receipt is not None:
            # This is an engine-side handshake, independent of log filtering.
            with Path(receipt).open("x", encoding="utf-8") as stream:
                config = dict(
                    schema=1, pid=os.getpid(), ablation=self.workflow_planner.ablation,
                    wide_bank=self.workflow_planner.wide_hold_seconds > 0,
                    proactive_preemption=self._workflow_allow_preemption,
                    fit_sha256=fit.fit_sha256,
                    scheduler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                )
                if tuning is not None:
                    config.update(tuning=tuning, zombie_only=self.workflow_planner.zombie_only,
                                  full_batch_fast=self._workflow_full_batch_fast)
                if tp == 2:
                    config.update(
                        tensor_parallel_size=tp,
                        kv_bw_profile=("qwen3_moe_geomean_weights" if is_moe else "dense_weights"),
                        kv_bw_crossover=kv_bw_crossover,
                    )
                json.dump(config, stream, sort_keys=True)
        self._audit("init", fit_sha256=fit.fit_sha256, fit_records=fit.active_fit_record_count)

    @staticmethod
    def _derive_kv_bw_params(vllm_config, spec):
        """Derive HBM weight-vs-KV parity K_parity = M_eff / b_KV and crossover L0 = K_parity / B."""
        model = vllm_config.model_config
        hf = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
        if hf is None:
            return None, None
        try:
            n_layers = int(hf.num_hidden_layers)
            hidden = int(hf.hidden_size)
            n_heads = int(hf.num_attention_heads)
            n_kv = int(getattr(hf, "num_key_value_heads", n_heads))
            head_dim = int(getattr(hf, "head_dim", hidden // n_heads))
            vocab = int(hf.vocab_size)
            weight_elem = int(model.dtype.itemsize)
            kv_elem = int(spec.dtype.itemsize) if getattr(spec, "dtype", None) is not None else weight_elem
            batch = max(1, int(vllm_config.scheduler_config.max_num_seqs))
            qkv_o = 2 * hidden * (n_heads * head_dim) + 2 * hidden * (n_kv * head_dim)
            embed_mult = 1 if getattr(hf, "tie_word_embeddings", False) else 2
            embed = embed_mult * vocab * hidden
            if getattr(hf, "model_type", None) == "qwen3_moe":
                params_res = n_layers * (qkv_o + resident_mlp_params_per_layer(hf)) + embed
                params_act = n_layers * (qkv_o + active_mlp_params_per_layer(hf)) + embed
                params = math.sqrt(float(params_act) * float(params_res))
            else:
                mlp = 3 * hidden * int(hf.intermediate_size)
                params = float(n_layers * (qkv_o + mlp) + embed)
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return None, None
        weight_bytes = params * weight_elem
        kv_bytes_per_tok = 2 * n_layers * n_kv * head_dim * kv_elem
        # Under TP=2, both weights and KV heads shard evenly across ranks,
        # so the per-rank parity ratio equals the global ratio.
        if weight_bytes <= 0 or kv_bytes_per_tok <= 0:
            return None, None
        kv_parity_tokens = float(weight_bytes) / float(kv_bytes_per_tok)
        return kv_parity_tokens / float(batch), kv_parity_tokens

    @classmethod
    def _derive_kv_bw_crossover(cls, vllm_config, spec):
        return cls._derive_kv_bw_params(vllm_config, spec)[0]

    def _audit(self, event, **fields):
        if self._workflow_audit is not None:
            with self._workflow_audit.open("a", encoding="utf-8") as stream:
                json.dump(dict(event=event, **fields), stream)
                stream.write("\n")

    def _workflow_token_seconds(self):
        if self._workflow_ablation == "fixed_decode":
            return 0.05
        return self._workflow_decode_clock.estimate()

    def _index_waiting_request(self, request, *, now=None, prepend=False):
        rid = request.request_id
        entry = self.workflow_planner.bindings.get(rid)
        if entry is None:
            self._workflow_ordinary_waiting[rid] = request
            if prepend:
                self._workflow_ordinary_waiting.move_to_end(rid, last=False)
            return
        _, chain = entry
        stamp = time.monotonic() if now is None else now
        if not chain.failed and chain.deadline > stamp:
            self._workflow_live_waiting[rid] = request
            heapq.heappush(self._workflow_expiry_heap, (chain.deadline, rid))

    def _drop_indexed_waiting(self, rid):
        self._workflow_live_waiting.pop(rid, None)
        self._workflow_ordinary_waiting.pop(rid, None)

    def _active_waiting_snapshot(self, now):
        """Return unexpired workflow + ordinary waiting requests in O(active)."""
        heap = self._workflow_expiry_heap
        bindings = self.workflow_planner.bindings
        live = self._workflow_live_waiting
        while heap and heap[0][0] <= now:
            _, rid = heapq.heappop(heap)
            if rid in live:
                entry = bindings.get(rid)
                if entry is None or entry[1].failed or entry[1].deadline <= now:
                    live.pop(rid, None)
        active = []
        requests = self.requests
        if self._workflow_ordinary_waiting:
            stale_ord = []
            for rid, req in self._workflow_ordinary_waiting.items():
                if requests.get(rid) is not req or req.is_finished() or req.status == RequestStatus.RUNNING:
                    stale_ord.append(rid)
                else:
                    active.append(req)
            for rid in stale_ord:
                self._workflow_ordinary_waiting.pop(rid, None)
        if live:
            stale_live = []
            for rid, req in live.items():
                entry = bindings.get(rid)
                if (
                    entry is None or entry[1].failed or entry[1].deadline <= now
                    or requests.get(rid) is not req or req.is_finished()
                    or req.status == RequestStatus.RUNNING
                ):
                    stale_live.append(rid)
                else:
                    active.append(req)
            for rid in stale_live:
                live.pop(rid, None)
        return active, tuple(r.request_id for r in active)

    def add_request(self, request):
        now = time.monotonic()
        params = request.sampling_params
        extra = (params.extra_args or {}) if params is not None else {}
        if "ours1" in extra:
            try:
                if request.resumable:
                    raise ValueError("streaming-input sessions are not supported")
                member = Member.parse(extra["ours1"])
                if max(member.widths) > self.max_num_active_reqs:
                    raise ValueError("workflow width exceeds max active requests")
                if member.generation_caps and member.generation_caps[member.stage] != request.max_tokens:
                    raise ValueError("current stage cap does not match max_tokens")
                self.workflow_planner.register(
                    request.request_id, member, now=now, wall_now=time.time()
                )
                self._audit("bind", request_id=request.request_id, chain_id=member.chain_id,
                            stage=member.stage, member=member.member, widths=member.widths)
            except ValueError as exc:
                # A malformed request must not crash the shared EngineCore.
                # Only distinct validation errors are logged.
                error = str(exc)
                if error not in self._workflow_invalid_metadata:
                    self._workflow_invalid_metadata.add(error)
                    logger.warning("Ignoring invalid Ours1 metadata: %s", error)
                self._audit("invalid_metadata", request_id=request.request_id, reason=error)
        super().add_request(request)
        self._index_waiting_request(request, now=now, prepend=False)

    @staticmethod
    def _workflow_view(request):
        return RequestView(
            request.request_id, request.num_prompt_tokens,
            request.num_output_tokens, request.num_computed_tokens,
            request.max_tokens, request.arrival_time,
        )

    def _workflow_kv_usage(self, view):
        """Separate allocated blocks from blocks that really return to the free pool."""
        groups = self.kv_cache_manager.get_blocks(view.request_id).blocks
        unique = {b.block_id: b for b in (groups[0] if groups else ()) if not b.is_null}
        reclaimable = sum(b.ref_cnt == 1 for b in unique.values())
        lookahead = self.workflow_planner.lookahead_blocks(view, self.block_size)
        return reclaimable, max(0, lookahead - len(unique))

    def _workflow_kv_alloc_and_growth(self, view):
        """Fast O(1) allocated blocks and upcoming KV growth for single-group dense FullAttention."""
        groups = self.kv_cache_manager.get_blocks(view.request_id).blocks
        allocated = len(groups[0]) if groups else 0
        lookahead = self.workflow_planner.lookahead_blocks(view, self.block_size)
        return allocated, max(0, lookahead - allocated)

    def _workflow_kv_growth(self, view):
        return self._workflow_kv_alloc_and_growth(view)[1]

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        trace = self._workflow_tuning_trace
        if trace is not None:
            rid = request.request_id
            binding = self.workflow_planner.bindings.get(rid)
            member = binding[0] if binding is not None else None
            reason = self._workflow_proactive_reasons.get(rid)
            print(json.dumps(dict(event="preempt", time=timestamp, id=rid,
                                  path="proactive" if reason else "native", reason=reason,
                                  chain=member.chain_id if member else None,
                                  stage=member.stage if member else None,
                                  generated=request.num_output_tokens)), file=trace)
        result = super()._preempt_request(request, timestamp, drop_stale_output)
        self._index_waiting_request(request, now=timestamp, prepend=True)
        return result

    def _workflow_displace(self, waiting, running, native_free, now, token_seconds):
        """Use V1's native preemption path, with no same-step victim resume."""
        self._workflow_last_displacement = self.current_step
        running_views = [self._workflow_view(r) for r in running]
        waiting_views = [self._workflow_view(r) for r in waiting]
        usage = {r.request_id: self._workflow_kv_usage(r) for r in running_views}
        native_blocks = {rid: counts[0] for rid, counts in usage.items()}
        growth = {rid: counts[1] for rid, counts in usage.items()}
        plan = self._workflow_plan
        prefix_set = set(plan.prefix_visible)
        prefix_blocks = sum(
            self.workflow_planner.lookahead_blocks(r, self.block_size)
            for r in waiting_views if r.request_id in prefix_set
        )
        move = self.workflow_planner.propose_displacement(
            waiting_views, running_views,
            native_blocks=native_blocks, free_blocks=native_free,
            block_size=self.block_size, now=now, token_seconds=token_seconds,
            slots=plan.remaining_slots, skip_waiting=plan.prefix_visible,
            handoff_by_chain=plan.handoff_by_chain, admissions=plan.admissions,
            target_chain=plan.wide_target, running_growth=growth, prefix_blocks=prefix_blocks,
            wide_reserved=plan.wide_reserved,
        )
        if move is None:
            return
        by_id = {r.request_id: r for r in running}
        victims = [by_id[rid] for rid in move.victims]
        if not all(self._request_blocks_can_be_freed(r) and r.num_in_flight_tokens == 0 for r in victims):
            return
        victims_set = set(move.victims)
        visible = plan.prefix_visible + move.replacement + move.retained
        targets = set(visible)
        fresh_usage = {r.request_id: self._workflow_kv_usage(r) for r in running_views}
        needed = sum(
            self.workflow_planner.lookahead_blocks(r, self.block_size)
            for r in waiting_views if r.request_id in targets
        ) + sum(g for rid, (_, g) in fresh_usage.items() if rid not in victims_set)
        pool = self.kv_cache_manager.block_pool
        expected_free = pool.get_num_free_blocks() + sum(fresh_usage[rid][0] for rid in victims_set)
        if expected_free < needed:
            self._audit("replacement_kv_rejected", phase="before", free=expected_free, needed=needed)
            return
        self.running = [r for r in self.running if r.request_id not in victims_set]
        if self._workflow_tuning_trace is not None:
            self._workflow_proactive_reasons = dict(zip(move.victims, move.victim_reasons))
        try:
            for r in victims:
                self._preempt_request(r, now)
        finally:
            self._workflow_proactive_reasons.clear()
        self._workflow_signature = None
        actual_free = pool.get_num_free_blocks()
        if actual_free < needed:
            # Fail closed: do not expose an unfunded replacement or resume its
            # victims this step. The next step replans from the actual pool.
            self._workflow_plan = Plan(())
            self._audit("replacement_kv_rejected", phase="after", free=actual_free, needed=needed)
            return
        merged_scores = {
            rid: plan.admitted_scores[rid]
            for rid in plan.prefix_visible + move.retained
            if rid in plan.admitted_scores
        }
        merged_scores.update(dict.fromkeys(move.replacement, move.replacement_score))
        self._workflow_plan = replace(
            plan, visible=visible,
            admitted_scores=merged_scores,
        )
        # Force a refresh after V1 consumed/partially consumed the replacement.
        self._audit("replacement", victims=move.victims, replacement=move.replacement,
                    retained=move.retained, dropped=move.dropped,
                    own_handoff_slots=plan.handoff_by_chain.get(
                        self.workflow_planner.bindings[move.replacement[0]][0].chain_id, 0),
                    effective_score=move.effective_score, victim_floor=move.victim_floor,
                    actual_free_blocks=actual_free, required_blocks=needed)

    def _schedule_hidden_waiting(self, throttle_prefills):
        """In synchronous FCFS hide pending work without copying the backlog."""
        saved = self.waiting
        self.waiting = type(saved)()
        try:
            return super().schedule(throttle_prefills)
        finally:
            inserted, self.waiting = self.waiting, saved
            # appendleft reverses iteration; preserve native reinsert order.
            self.waiting.prepend_requests(reversed(inserted))

    def _schedule_visible_waiting(self, throttle_prefills):
        plan = self._workflow_plan
        if plan.drain_all:
            output = super().schedule(throttle_prefills)
            for req in output.scheduled_new_reqs:
                self._drop_indexed_waiting(req.req_id)
            for rid in output.scheduled_cached_reqs.req_ids:
                self._drop_indexed_waiting(rid)
            return output
        visible = plan.visible
        if not visible:
            return self._schedule_hidden_waiting(throttle_prefills)
        visible_reqs = []
        live = self._workflow_live_waiting
        ordinary = self._workflow_ordinary_waiting
        requests = self.requests
        for rid in visible:
            req = live.get(rid) or ordinary.get(rid) or requests.get(rid)
            if req is not None and not req.is_finished():
                visible_reqs.append(req)
        if not visible_reqs:
            return self._schedule_hidden_waiting(throttle_prefills)
        visible_set = {r.request_id for r in visible_reqs}
        saved = self.waiting
        temp = type(saved)()
        temp.extend(visible_reqs)
        self.waiting = temp
        try:
            return super().schedule(throttle_prefills)
        finally:
            cur, self.waiting = self.waiting, saved
            remaining = {r.request_id for r in cur}
            inserted = [r for r in cur if r.request_id not in visible_set]
            for req in visible_reqs:
                if req.request_id not in remaining:
                    try:
                        saved.remove(req)
                    except ValueError:
                        pass
                    self._drop_indexed_waiting(req.request_id)
            if inserted:
                saved.prepend_requests(reversed(inserted))
                for req in reversed(inserted):
                    self._index_waiting_request(req, prepend=True)

    def schedule(self, throttle_prefills=False):
        step_start = time.monotonic()
        self._workflow_decode_sample = None
        running = tuple(self.running)
        # The one remaining token is the previous output. A request that
        # rebuilt only its prompt after preemption is not yet a decoder.
        decode = tuple(
            (r, r.num_output_tokens) for r in running
            if r.num_output_tokens and r.num_computed_tokens >= r.num_tokens - 1
        )
        planned_waiting = bool(self.workflow_planner.bindings and self.waiting)
        slots = max(0, self.max_num_active_reqs - len(running) - self.num_waiting_for_streaming_input)
        can_displace = (
            self._workflow_allow_preemption
            and not throttle_prefills
            and self.pause_state == PauseState.UNPAUSED
            and self.current_step - self._workflow_last_displacement >= 15
        )
        fast_step = False
        if not planned_waiting:
            output = super().schedule(throttle_prefills)
            if self._workflow_ordinary_waiting:
                for req in output.scheduled_new_reqs:
                    self._drop_indexed_waiting(req.req_id)
                for rid in output.scheduled_cached_reqs.req_ids:
                    self._drop_indexed_waiting(rid)
        elif slots == 0 and self._workflow_full_batch_fast:
            self._workflow_plan = Plan(())
            if can_displace:
                marker = (self.workflow_planner.epoch, len(self.waiting),
                          tuple(r.request_id for r in running))
                if marker != self._workflow_full_ineligible:
                    active_waiting, _ = self._active_waiting_snapshot(step_start)
                    if self.workflow_planner.has_ready_workflow(active_waiting, running, step_start):
                        self._workflow_full_ineligible = None
                        self._workflow_displace(
                            active_waiting, running, self.kv_cache_manager.block_pool.get_num_free_blocks(),
                            step_start, self._workflow_token_seconds(),
                        )
                    else:
                        # Without admission/retirement a previously incomplete
                        # cohort can't become complete just by time advancing.
                        self._workflow_full_ineligible = marker
            if not self._workflow_plan.visible:
                output = self._schedule_hidden_waiting(throttle_prefills)
                fast_step = True
            else:
                output = self._schedule_visible_waiting(throttle_prefills)
            if output.preempted_req_ids or output.scheduled_new_reqs:
                self._workflow_full_ineligible = None
        else:
            self._workflow_full_ineligible = None
            now = step_start
            active_waiting, active_ids = self._active_waiting_snapshot(now)
            native_free = self.kv_cache_manager.block_pool.get_num_free_blocks()
            seconds = self._workflow_token_seconds()
            if slots == 0:
                # Preserve standby across full-batch arrivals and avoid scanning
                # the entire waiting queue on every step when no slot is free.
                self._workflow_plan = Plan(())
                if can_displace and self.workflow_planner.has_ready_workflow(active_waiting, running, now):
                    self._workflow_displace(active_waiting, running, native_free, now, seconds)
                    active_waiting, active_ids = self._active_waiting_snapshot(now)
            else:
                signature = (active_ids, tuple(r.request_id for r in running),
                             slots, self.workflow_planner.epoch)
                cooldown_ready = (
                    self.current_step - self._workflow_last_plan_step >= self._workflow_plan_cooldown
                )
                has_unplanned_arrival = (
                    self._workflow_last_planned_waiting is None
                    or not set(active_ids).issubset(self._workflow_last_planned_waiting)
                )
                kv_trigger = (
                    self._workflow_plan.kv_deferred and native_free > self._workflow_native_free
                )
                standby_exhausted = (
                    self._workflow_standby_filtered
                    and not self.workflow_planner.standby
                    and cooldown_ready
                )
                fit_retry = cooldown_ready and self._workflow_plan.fit_deferred
                need_plan = (
                    signature != self._workflow_signature
                    or now >= self._workflow_plan.refresh_at
                    or kv_trigger
                    or fit_retry
                )
                if need_plan:
                    running_views = [self._workflow_view(r) for r in running]
                    # Native KV is already allocated for the running set. Charge
                    # only its upcoming growth against the unallocated pool, and
                    # bound Stage-0 admissions by the HBM weight-parity KV knee.
                    running_reserved = 0
                    growth = 0
                    for r in running_views:
                        alloc, gr = self._workflow_kv_alloc_and_growth(r)
                        running_reserved += alloc + gr
                        growth += gr
                    phys_free = max(0, native_free - growth)
                    stage0_free = (
                        min(phys_free, max(0, self._workflow_stage0_kv_cap_blocks - running_reserved))
                        if self._workflow_stage0_kv_cap_blocks is not None
                        else None
                    )
                    fit_stats = self.workflow_planner.forecaster.stats
                    before = fit_stats["estimate_calls"]
                    empty_trigger = not running
                    time_trigger = now >= self._workflow_plan.refresh_at
                    allow_fit = (
                        empty_trigger
                        or (kv_trigger and (cooldown_ready or not self.workflow_planner.standby))
                        or time_trigger
                        or fit_retry
                        or (has_unplanned_arrival and cooldown_ready)
                        or standby_exhausted
                        or (not self.workflow_planner.standby and cooldown_ready)
                    )
                    reuse_standby = (not has_unplanned_arrival) or (not allow_fit)
                    self._workflow_plan = self.workflow_planner.plan(
                        [self._workflow_view(r) for r in active_waiting],
                        running_views, slots=slots, free_blocks=phys_free,
                        block_size=self.block_size, now=now, token_seconds=seconds,
                        reuse_standby=reuse_standby, allow_fit=allow_fit,
                        stage0_free_blocks=stage0_free,
                    )
                    self._workflow_signature = signature
                    self._workflow_native_free = native_free
                    if self._workflow_plan.fit_ran:
                        self._workflow_last_plan_step = self.current_step
                        self._workflow_last_planned_waiting = frozenset(active_ids)
                        self._workflow_standby_filtered = self._workflow_plan.standby_filtered
                    elif self._workflow_last_planned_waiting is not None:
                        admitted_now = set(self._workflow_plan.fast_track) | set(self._workflow_plan.standby_refill)
                        if admitted_now:
                            self._workflow_last_planned_waiting = self._workflow_last_planned_waiting | admitted_now
                    if self._workflow_audit is not None:
                        if self._workflow_plan.drain_all:
                            audit_visible = tuple(r.request_id for r in self.waiting)
                            audit_hidden = []
                        else:
                            audit_visible = self._workflow_plan.visible
                            vis_set = set(audit_visible)
                            audit_hidden = [r.request_id for r in self.waiting if r.request_id not in vis_set]
                        self._audit("plan", visible=audit_visible,
                                    hidden=audit_hidden,
                                    fit_estimates=fit_stats["estimate_calls"] - before,
                                    native_free=native_free, running_growth=growth, slots=slots,
                                    fast_track=self._workflow_plan.fast_track,
                                    handoff_reserved=self._workflow_plan.handoff_reserved,
                                    wide_reserved=self._workflow_plan.wide_reserved,
                                    wide_admitted=self._workflow_plan.wide_admitted,
                                    standby_refill=self._workflow_plan.standby_refill)
                if can_displace and self._workflow_plan.blocked_cohorts:
                    self._workflow_displace(active_waiting, running, native_free, now, seconds)
            output = self._schedule_visible_waiting(throttle_prefills)
        trace = self._workflow_tuning_trace
        if trace is not None and self.current_step % 32 == 0:
            scheduled = output.num_scheduled_tokens
            decode_n = sum(scheduled.get(r.request_id) == 1 for r, _ in decode)
            print(json.dumps(dict(event="schedule", time=step_start,
                                  cpu_ms=(time.monotonic() - step_start) * 1000,
                                  waiting=len(self.waiting), full=slots == 0, fast=fast_step,
                                  token_seconds=self._workflow_token_seconds(), ready_decode=len(decode),
                                  scheduled_decode=decode_n,
                                  other_scheduled_tokens=sum(scheduled.values()) - decode_n)),
                  file=trace)
        min_decode_batch = min(4, self.max_num_active_reqs)
        if len(decode) >= min_decode_batch and output.num_scheduled_tokens:
            self._workflow_decode_sample = (step_start, decode)
        dispatch_at = time.monotonic() if output.scheduled_new_reqs else None
        for request in output.scheduled_new_reqs:
            rid = request.req_id
            self.workflow_planner.record_dispatch(rid, self._workflow_plan.admitted_scores.get(rid),
                                                  now=dispatch_at)
        if self._workflow_slot_trace is not None and output.num_scheduled_tokens:
            held = self._workflow_plan.wide_reserved if planned_waiting else 0
            idle_slots = max(0, self.max_num_active_reqs - len(self.running) - self.num_waiting_for_streaming_input)
            self._workflow_slot_trace.write(f"{step_start:.9f} {held} {idle_slots}\n")
        if self._workflow_audit is not None:
            fast = set(self._workflow_plan.fast_track)
            refill = set(self._workflow_plan.standby_refill)
            wide = set(self._workflow_plan.wide_admitted)
            for rid in output.num_scheduled_tokens:
                if rid in self.workflow_planner.bindings and rid not in self._workflow_audit_dispatched:
                    self._workflow_audit_dispatched.add(rid)
                    path = (
                        "fast_track" if rid in fast else "wide_hold" if rid in wide else
                        "standby_refill" if rid in refill else "planned"
                    )
                    self._audit("first_dispatch", request_id=rid, path=path)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        result = super().update_from_output(scheduler_output, model_runner_output)
        if self._workflow_decode_sample is not None:
            start, ready = self._workflow_decode_sample
            self._workflow_decode_sample = None
            self._workflow_decode_clock.observe(
                time.monotonic() - start, len(ready),
                sum(r.num_output_tokens > before for r, before in ready),
            )
        return result

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            if self._workflow_slot_trace is not None:
                self._workflow_slot_trace.close()

    def _free_request(self, request, delay_free_blocks=False):
        result = super()._free_request(request, delay_free_blocks=delay_free_blocks)
        rid = request.request_id
        self._drop_indexed_waiting(rid)
        entry = self.workflow_planner.bindings.get(rid)
        bound = entry is not None
        self.workflow_planner.finish(
            rid,
            succeeded=request.status in (
                RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED,
            ),
            prompt=request.num_prompt_tokens, generated=request.num_output_tokens,
            now=time.monotonic(),
        )
        if entry is not None and entry[1].failed:
            for sibling_rid in entry[1].active.values():
                self._workflow_live_waiting.pop(sibling_rid, None)
        self._workflow_audit_dispatched.discard(rid)
        if bound:
            self._audit("finish", request_id=rid, status=request.status.name,
                        output_tokens=request.num_output_tokens)
        return result
