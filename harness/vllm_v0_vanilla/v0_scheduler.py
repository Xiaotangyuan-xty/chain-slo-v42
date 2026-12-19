"""Vanilla vLLM V0 (0.6.3.post2) scheduler adapter reusing Ours v2 core policy."""

from collections import deque
from dataclasses import replace
import logging
import math
import os
from pathlib import Path
import time

from vllm.core.scheduler import Scheduler
from vllm.core.block.cpu_gpu_block_allocator import NullBlock
from vllm.sequence import SequenceStatus

from ours1.strategy import flags, refill_due, tail_at_risk, tail_pressure
from ours1.chain_forecast import StageForecaster
from ours1.decode_clock import DecodeProgressClock, HorizonClock
from ours1.qwen3_moe_profile import active_mlp_params_per_layer, resident_mlp_params_per_layer
from ours1.v1_policy import ABLATIONS, Member, Plan, RequestView, WorkflowPlanner, waiting_deadline


logger = logging.getLogger("vllm.core.scheduler")
SUCCESS_STATUSES = (
    SequenceStatus.FINISHED_STOPPED,
    SequenceStatus.FINISHED_LENGTH_CAPPED,
)

# Engine-process side tables; the MP frontend forwards xargs over RPC.
REQUEST_XARGS = {}
SEQ_TARGET = {}


def _primary_seq(seq_group):
    seqs = seq_group.get_seqs()
    return seqs[0] if seqs else None


def _restore_waiting(saved, current, admitted):
    remaining = {sg.request_id for sg in current}
    admitted_ids = set(admitted)
    restored = deque(
        sg for sg in saved
        if sg.request_id in remaining or sg.request_id not in admitted_ids
    )
    for sg in reversed(current):
        if sg.request_id not in admitted_ids:
            restored.appendleft(sg)
    return restored


def _free_swapped_seq_safely(manager, seq):
    table = manager.block_tables.get(seq.seq_id)
    if table is None:
        return False
    allocator = manager.block_allocator
    physical = allocator._block_ids_to_allocator
    mismatched = any(
        not isinstance(block, NullBlock)
        and physical[block.block_id] is not getattr(block, "_allocator", None)
        for block in table.blocks
    )
    if not mismatched:
        return False
    manager._last_access_blocks_tracker.update_seq_blocks_last_access(
        seq.seq_id, table.physical_block_ids)
    manager._last_access_blocks_tracker.remove_seq(seq.seq_id)
    manager._computed_blocks_tracker.remove_seq(seq.seq_id)
    for block in table.blocks:
        if isinstance(block, NullBlock):
            continue
        origin = getattr(block, "_allocator", None)
        target = physical[block.block_id]
        if target is origin:
            allocator.free(block)
        else:
            target.free(block, keep_block_object=True)
            origin._block_pool.free_block(block)
    table._blocks.reset()
    del manager.block_tables[seq.seq_id]
    return True


class V0ReplayScheduler(Scheduler):
    """Native upstream V0 FCFS scheduler with exact-length replay target binding only."""

    def add_seq_group(self, seq_group):
        xargs = REQUEST_XARGS.pop(seq_group.request_id, None) or {}
        target = xargs.get("ours1_replay_target")
        if target is not None:
            for seq in seq_group.get_seqs():
                SEQ_TARGET[seq.seq_id] = int(target)
        super().add_seq_group(seq_group)

    def free_seq(self, seq):
        if not _free_swapped_seq_safely(self.block_manager, seq):
            super().free_seq(seq)

    def _clear_targets(self, seq_group):
        for seq in seq_group.get_seqs():
            SEQ_TARGET.pop(seq.seq_id, None)

    def _free_finished_seq_group(self, seq_group):
        # V0 also calls this directly if an async preemption victim finishes.
        super()._free_finished_seq_group(seq_group)
        if seq_group.is_finished():
            self._on_finished(seq_group)

    def _on_finished(self, sg):
        self._clear_targets(sg)

    def free_finished_seq_groups(self):
        stopped = tuple(self._async_stopped)
        super().free_finished_seq_groups()
        for sg in stopped:
            self._on_finished(sg)

    def abort_seq_group(self, request_id):
        rids = {request_id} if isinstance(request_id, str) else set(request_id)
        aborted = [
            sg
            for q in (self.waiting, self.running, self.swapped)
            for sg in q
            if sg.request_id in rids
        ]
        super().abort_seq_group(rids)
        for sg in aborted:
            self._clear_targets(sg)


class V0ChainScheduler(V0ReplayScheduler):
    """Ours v2 (Patch BW-WS) admission scheduler on vanilla upstream vLLM V0."""

    _init_model_config = None
    _init_fit_path = None
    _init_costs = None
    _init_v3 = None
    _init_ablation = "full"
    _init_domain_agnostic = False
    _init_urgency_lambda = 0.0
    _init_urgency_delta_stages = 1.0
    _init_kv_knee_cap_ratio = 0.5
    _init_planner_ablation = "full"
    _init_expiry_mode = "both"
    _init_native_visibility = "planner"
    _init_fast_track = False
    _init_latency_tbt_gate = True
    _init_idle_rescue = False
    _init_rescue_ttl_seconds = 60.0

    ABLATION_FLAGS = {
        "full": (True, True),
        "plus_a": (False, False),
        "plus_ab": (True, False),
        "plus_ac": (False, True),
    }

    def __init__(self, scheduler_config, cache_config, lora_config,
                 pipeline_parallel_size=1, output_proc_callback=None):
        super().__init__(
            scheduler_config, cache_config, lora_config,
            pipeline_parallel_size=pipeline_parallel_size,
            output_proc_callback=output_proc_callback,
        )
        self.block_size = int(cache_config.block_size)
        self.max_num_active_reqs = int(scheduler_config.max_num_seqs)
        self.current_step = 0

        ablation = str(self._init_ablation or "full")
        if ablation not in self.ABLATION_FLAGS:
            raise ValueError(f"Unsupported V0ChainScheduler ablation: {ablation}")
        enable_kv_bw_work, enable_kv_knee_cap = self.ABLATION_FLAGS[ablation]
        self.ablation = ablation
        self.planner_ablation = str(self._init_planner_ablation or "full")
        if self.planner_ablation != "full" and self.planner_ablation not in ABLATIONS:
            raise ValueError(f"Unsupported planner ablation: {self.planner_ablation}")
        self.expiry_mode = str(self._init_expiry_mode or "both")
        if self.expiry_mode not in ("both", "waiting_only", "running_only", "off"):
            raise ValueError(f"Unsupported expiry mode: {self.expiry_mode}")
        self.idle_rescue = bool(self._init_idle_rescue)
        if self.idle_rescue and self.expiry_mode not in ("both", "waiting_only"):
            raise ValueError("idle rescue requires waiting-request expiry")
        self.rescue_ttl_seconds = float(self._init_rescue_ttl_seconds)
        if not math.isfinite(self.rescue_ttl_seconds) or self.rescue_ttl_seconds <= 0:
            raise ValueError("rescue TTL must be positive and finite")
        self._rescue = None
        self.native_visibility = str(self._init_native_visibility or "planner")
        if self.native_visibility not in ("planner", "all"):
            raise ValueError(f"Unsupported native visibility: {self.native_visibility}")
        self.v3 = dict(mode="off", interval=64, threshold=0.45, margin=1.25)
        self.v3.update(self._init_v3 or {})
        mode = self.v3["mode"]
        if mode not in ("off", "a", "b", "ab", "bc", "abc"):
            raise ValueError("invalid v3 ablation: C requires B")
        if (type(self.v3["interval"]) is not int or self.v3["interval"] <= 0
                or not 0 < self.v3["threshold"] <= 1
                or not math.isfinite(self.v3["margin"]) or self.v3["margin"] < 1):
            raise ValueError("invalid v3 parameters")
        self.recheck_throughput = "b" in mode
        self.require_replacement = "c" in mode
        self.kv_bw_work_enabled = enable_kv_bw_work
        self.kv_knee_cap_enabled = enable_kv_knee_cap
        self.domain_agnostic = bool(self._init_domain_agnostic)
        self.urgency_lambda = max(0.0, float(self._init_urgency_lambda))
        self.urgency_delta_stages = max(0.0, float(self._init_urgency_delta_stages))
        kv_cap_ratio = float(self._init_kv_knee_cap_ratio)
        if not math.isfinite(kv_cap_ratio) or kv_cap_ratio <= 0.0:
            raise ValueError(f"kv_knee_cap_ratio must be positive finite, got {kv_cap_ratio}")
        self.kv_knee_cap_ratio = kv_cap_ratio

        model_config = self._init_model_config
        derived_crossover, kv_parity_tokens, kv_bw_profile = self._derive_kv_bw_params(
            model_config, cache_config, scheduler_config
        )
        self.kv_parity_tokens = kv_parity_tokens
        self.kv_bw_profile = kv_bw_profile
        self.kv_bw_crossover = derived_crossover if enable_kv_bw_work else None
        self._workflow_stage0_kv_cap_blocks = (
            max(1, int(kv_parity_tokens * self.kv_knee_cap_ratio / float(self.block_size)))
            if enable_kv_knee_cap and kv_parity_tokens is not None
            else None
        )

        fit_path = Path(self._init_fit_path)
        myopic = self.planner_ablation == "myopic_stage"
        fit = StageForecaster.load(
            fit_path, costs=self._init_costs,
            include_future_work=self.planner_ablation != "no_future_work" and not myopic,
            include_future_critical=self.planner_ablation != "no_future_critical" and not myopic,
            include_future_credit=self.planner_ablation != "no_future_credit" and not myopic,
            kv_bw_crossover=self.kv_bw_crossover,
            adaptive_throughput="a" in mode,
            latency_tbt_gate=bool(self._init_latency_tbt_gate),
            domain_agnostic=self.domain_agnostic,
            urgency_lambda=self.urgency_lambda,
            urgency_delta_stages=self.urgency_delta_stages,
        )
        if not fit.records:
            raise ValueError("Ours v2 V0 requires a nonempty frozen FIT bank")
        if mode != "off" and not fit.fit_by_shape.get((1, (1,))):
            raise ValueError("v3 requires singleton records in the frozen FIT bank")
        self.fit_sha256 = fit.fit_sha256
        assert fit.domain_agnostic is self.domain_agnostic
        assert math.isclose(fit.urgency_lambda, self.urgency_lambda, rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(fit.urgency_delta_stages, self.urgency_delta_stages, rel_tol=0.0, abs_tol=1e-9)

        if enable_kv_bw_work:
            assert self.kv_bw_crossover is not None and self.kv_bw_crossover > 0
            assert fit.kv_bw_crossover == self.kv_bw_crossover
        else:
            assert self.kv_bw_crossover is None and fit.kv_bw_crossover is None
        if enable_kv_knee_cap:
            assert self._workflow_stage0_kv_cap_blocks is not None and self._workflow_stage0_kv_cap_blocks > 0
        else:
            assert self._workflow_stage0_kv_cap_blocks is None

        self.workflow_planner = WorkflowPlanner(
            fit, wide_hold_seconds=0.0, ablation=self.planner_ablation,
            zombie_only=True, fast_track=bool(self._init_fast_track),
        )
        self._workflow_plan = Plan(())
        self._workflow_signature = None
        self._workflow_native_free = 0
        self._workflow_plan_cooldown = 15
        self._workflow_last_plan_step = -15
        self._workflow_last_planned_waiting = None
        self._workflow_standby_filtered = False
        self._workflow_decode_sample = None
        self.trace_fit = os.environ.get("OURS_TRACE_FIT") == "1"
        self.policy_flags = flags(os.environ.get("OURS_POLICY_FLAGS", ""))
        self.tail_control = "C" in self.policy_flags
        self.workflow_planner.risk_gate = "E" in self.policy_flags
        self.workflow_planner.spare_fill = "A" in self.policy_flags
        clock = HorizonClock if "B" in self.policy_flags else DecodeProgressClock
        self._workflow_decode_clock = clock()
        self.expired_groups = []
        self._workflow_dispatched = set()
        self._workflow_invalid_metadata = set()
        self._ablation_metrics = dict(
            schedule_time=0.0, native_calls=0, native_time=0.0,
            waiting_sum=0, waiting_max=0, visible_sum=0, visible_max=0,
            expired_running=0, expired_waiting=0, kv_deferred=0,
            cap_steps=0, cap_free_min=None,
            rescue_retained=0, rescue_scheduled=0, rescue_completed=0,
            rescue_preempted=0, rescue_expired=0,
        )

        logger.info(
            "Ours V0 scheduler initialized: ablation=%s, v3=%s, kv_bw_work=%s, kv_knee_cap=%s, "
            "fit_records=%d, kv_bw_crossover=%s, stage0_kv_cap_blocks=%s, gpu_blocks=%d, "
            "block_size=%d, slots=%d, fit_sha256=%s",
            self.ablation, self.v3,
            self.kv_bw_work_enabled,
            self.kv_knee_cap_enabled,
            fit.active_fit_record_count,
            f"{self.kv_bw_crossover:.1f}" if self.kv_bw_crossover else "off",
            self._workflow_stage0_kv_cap_blocks,
            self.block_manager.num_total_gpu_blocks,
            self.block_size,
            self.max_num_active_reqs,
            self.fit_sha256,
        )

    @staticmethod
    def _derive_kv_bw_params(model_config, cache_config, scheduler_config):
        """Identical HBM weight-vs-KV parity K_parity = M_eff / b_KV and L0 = K_parity / B."""
        if model_config is None:
            return None, None, "none"
        hf = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
        if hf is None:
            return None, None, "none"
        try:
            n_layers = int(hf.num_hidden_layers)
            hidden = int(hf.hidden_size)
            n_heads = int(hf.num_attention_heads)
            n_kv = int(getattr(hf, "num_key_value_heads", n_heads))
            head_dim = int(getattr(hf, "head_dim", hidden // n_heads))
            vocab = int(hf.vocab_size)
            weight_elem = int(model_config.dtype.itemsize)
            kv_elem = weight_elem
            if getattr(cache_config, "cache_dtype", "auto") in ("fp8", "fp8_e5m2", "fp8_e4m3"):
                kv_elem = 1
            batch = max(1, int(scheduler_config.max_num_seqs))
            qkv_o = 2 * hidden * (n_heads * head_dim) + 2 * hidden * (n_kv * head_dim)
            embed_mult = 1 if getattr(hf, "tie_word_embeddings", False) else 2
            embed = embed_mult * vocab * hidden
            if getattr(hf, "model_type", None) == "qwen3_moe":
                params_res = n_layers * (qkv_o + resident_mlp_params_per_layer(hf)) + embed
                params_act = n_layers * (qkv_o + active_mlp_params_per_layer(hf)) + embed
                params = math.sqrt(float(params_act) * float(params_res))
                profile = "qwen3_moe_geomean_weights"
            else:
                mlp = 3 * hidden * int(hf.intermediate_size)
                params = float(n_layers * (qkv_o + mlp) + embed)
                profile = "dense_weights"
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return None, None, "none"
        weight_bytes = params * weight_elem
        kv_bytes_per_tok = 2 * n_layers * n_kv * head_dim * kv_elem
        # Under TP=2/TP=4, weights and full-attention KV heads shard evenly across ranks,
        # so the per-rank parity ratio equals the global ratio.
        if weight_bytes <= 0 or kv_bytes_per_tok <= 0:
            return None, None, "none"
        kv_parity_tokens = float(weight_bytes) / float(kv_bytes_per_tok)
        return kv_parity_tokens / float(batch), kv_parity_tokens, profile

    def _expired(self, sg, member, chain, now):
        if chain.failed or chain.deadline <= now:
            return True
        if member.ttft_slo_s is None:
            return False
        generated = _primary_seq(sg).get_output_len()
        if not generated:
            return waiting_deadline(member, chain) <= now
        # V0 sets first_token_time in the output processor, in Unix seconds.
        # With async output, the first sample may be appended one step earlier.
        first = sg.metrics.first_token_time
        if first is not None:
            first_monotonic = first + chain.deadline - member.deadline_unix_s
            return first_monotonic > waiting_deadline(member, chain)
        return (self.use_async_output_proc and generated == 1 and first is None
                and waiting_deadline(member, chain) <= now)

    def _flush_running(self, sg):
        """Resolve a pending final token before making any irreversible decision."""
        if self.use_async_output_proc:
            self.output_proc_callback(request_id=sg.request_id)
        if sg.request_id not in self.workflow_planner.bindings:
            return False  # The MP callback processed a cancellation.
        if sg.is_finished():
            self.free_finished_seq_groups()
            return False
        return True

    def _terminate(self, groups):
        # Native abort removes physical queue entries and releases KV. It
        # normally comes from a disconnected client, so emit a terminal
        # receipt separately for these still-connected replay requests.
        live = [rid for rid in groups if rid in self.workflow_planner.bindings]
        if live:
            self.abort_seq_group(live)
            self.expired_groups.extend(groups[rid] for rid in live)

    def _clear_rescue(self, request_id, outcome=None):
        if self._rescue is not None and self._rescue["group"].request_id == request_id:
            self._rescue = None
            if outcome is not None:
                self._ablation_metrics[outcome] += 1
                logger.info("Ours rescue request=%s outcome=%s metrics=%s", request_id, outcome,
                            {key: value for key, value in self._ablation_metrics.items()
                             if key.startswith("rescue_")})

    def _stop_rescue(self, reason):
        if self._rescue is None:
            return
        sg = self._rescue["group"]
        if sg in self.running and not self._flush_running(sg):
            self._clear_rescue(sg.request_id)
            return
        seq = _primary_seq(sg)
        computed = seq.data.get_num_computed_tokens()
        prefill = seq.get_prompt_len() if seq.get_output_len() else min(computed, seq.get_prompt_len())
        self._clear_rescue(sg.request_id, reason)
        if any(sg in queue for queue in (self.waiting, self.running, self.swapped)):
            self._terminate({sg.request_id: (sg, reason, prefill)})
        else:
            assert sg.request_id not in self._workflow_dispatched
            seq.status = SequenceStatus.FINISHED_ABORTED
            self._retire_seq_group(sg, aborted=True)
            self.expired_groups.append((sg, reason, prefill))

    def _offer_rescue(self, sg, member, now):
        if (not self.idle_rescue or self._rescue is not None
                or member.stage != 0 or member.widths != (1,)
                or sg.request_id in self._workflow_dispatched
                or _primary_seq(sg).get_output_len()
                or _primary_seq(sg).data.get_num_computed_tokens()):
            return False
        self._rescue = dict(group=sg, expires_at=now + self.rescue_ttl_seconds)
        self._ablation_metrics["rescue_retained"] += 1
        logger.info("Ours rescue request=%s retained ttl=%.3f", sg.request_id, self.rescue_ttl_seconds)
        return True

    def _expire_requests(self, now):
        """Retire hard deadlines before native scheduling, including chunked prefill."""
        bindings = self.workflow_planner.bindings
        if not bindings or self.expiry_mode == "off":
            return
        expired = {}
        queues = []
        if self.expiry_mode in ("both", "running_only"):
            queues.extend((("running", self.running), ("swapped", self.swapped)))
        if self.expiry_mode in ("both", "waiting_only"):
            queues.append(("waiting", self.waiting))
        # The async callback can process MP input (including cancellations).
        for state, queue in queues:
            for sg in tuple(queue):
                rid = sg.request_id
                if self._rescue is not None and rid == self._rescue["group"].request_id:
                    continue
                entry = bindings.get(rid)
                if entry is None:
                    continue
                member, chain = entry
                seq = _primary_seq(sg)
                if not self._expired(sg, member, chain, now):
                    continue
                if state == "waiting" and self._offer_rescue(sg, member, now):
                    continue
                if state == "running":
                    if not self._flush_running(sg) or not self._expired(sg, member, chain, now):
                        continue
                started = rid in self._workflow_dispatched or state != "waiting"
                reason = "expired_running" if started else "expired_waiting"
                # An unstarted request owns a prompt but has computed none of it.
                computed = seq.data.get_num_computed_tokens()
                prefill = seq.get_prompt_len() if seq.get_output_len() else min(computed, seq.get_prompt_len())
                expired[rid] = (sg, reason, prefill)
        if expired:
            for reason in ("expired_running", "expired_waiting"):
                self._ablation_metrics[reason] += sum(
                    item[1] == reason for item in expired.values()
                )
            self._terminate(expired)
        if self._rescue is not None:
            sg = self._rescue["group"]
            if sg in self.waiting:
                self.waiting.remove(sg)

    def _stage0_capacity(self, physical, reserved):
        if self._workflow_stage0_kv_cap_blocks is None:
            return physical
        return min(physical, max(0, self._workflow_stage0_kv_cap_blocks - reserved))

    def _better_waiter(self, victim, density, now, seconds):
        """Require a fresh singleton that actually needs the released slot or KV."""
        if not self.waiting or self.swapped:
            return None
        planner = self.workflow_planner
        slots = self.max_num_active_reqs - len(self.running)
        for cid in planner._active_handoffs:
            chain = planner.chains.get(cid)
            if chain and chain.handoff and chain.handoff[1] > now:
                stage = chain.handoff[0]
                slots -= min(chain.contract.widths[stage - 1:stage + 1])
        if slots < 0:
            return None

        # Use the same lookahead reservations and hardware knee as admission.
        free = self.block_manager.get_num_free_gpu_blocks()
        reserved = growth = 0
        released = victim_growth = 0
        for sg in self.running:
            alloc, extra = self._workflow_kv_alloc_and_growth(sg, self._workflow_view(sg))
            if sg is victim:
                released = alloc
                victim_growth = extra
            else:
                reserved += alloc + extra
                growth += extra
        if not released:
            return None  # Unknown allocation cannot justify a speculative abort.
        before = self._stage0_capacity(max(0, free - growth - victim_growth),
                                       reserved + released + victim_growth)
        after = self._stage0_capacity(max(0, free + released - growth), reserved)
        for sg in self.waiting:
            entry = planner.bindings.get(sg.request_id)
            if not entry or sg.is_finished():
                continue
            member, chain = entry
            if member.request_type not in (0, 1) or chain.failed or chain.deadline <= now:
                continue
            view = self._workflow_view(sg)
            if view.generated or not planner.latency_fits(member, chain, view, now, seconds):
                continue
            need = planner.lookahead_blocks(view, self.block_size)
            if need > after or (slots > 0 and need <= before):
                continue
            goal = planner._estimate_goal(member.chain_id, member, chain, [view], now, seconds)
            if not planner._is_feasible(0, goal["probability"]) or not goal["remaining_work"]:
                continue
            candidate = goal["expected_credited_tokens"] / goal["remaining_work"]
            if candidate > self.v3["margin"] * density:
                return candidate
        return None

    def _recheck_running(self, now):
        """At most one early stop per step, followed by fresh admission."""
        planner = self.workflow_planner
        seconds = self._workflow_decode_clock.estimate()
        options = []
        if self.tail_control and not tail_pressure(
                len(self.running), len(self.waiting), self.max_num_active_reqs):
            return False
        for sg in self.running:
            entry = planner.bindings.get(sg.request_id)
            if not entry or entry[0].request_type != 1 or sg.is_finished() or sg.is_prefill():
                continue
            member, chain = entry
            generated = _primary_seq(sg).get_output_len()
            if self.tail_control and generated < 128:
                continue
            interval = 32 if self.tail_control else self.v3["interval"]
            checkpoint = generated // interval
            if checkpoint <= chain.last_recheck:
                continue
            chain.last_recheck = checkpoint
            view = self._workflow_view(sg)
            estimate = planner.forecaster.continuation(
                member.domain, view, chain.deadline - now, seconds, chain.neighbor_cache)
            if self.tail_control:
                eligible = tail_at_risk(estimate)
            else:
                eligible = estimate and estimate.credit_per_weighted_token < self.v3["threshold"]
            if eligible:
                options.append((estimate, sg, chain))
        for estimate, sg, chain in sorted(options, key=lambda row: row[0].credit_per_work):
            alternative = None
            competition = self.require_replacement or self.tail_control
            if competition:
                alternative = self._better_waiter(sg, estimate.credit_per_work, time.monotonic(), seconds)
                if alternative is None:
                    continue
            if not self._flush_running(sg):
                return True  # Finished or cancelled; the slot is already available.
            reason = "early_stop_competition" if competition else "early_stop_low_value"
            if chain.deadline <= time.monotonic():
                reason = "expired_running"
            # This records the admission opportunity. The fresh plan below
            # still arbitrates all cohorts, including workflow successors.
            seq = _primary_seq(sg)
            logger.info(
                "v3 stop chain=%s reason=%s generated=%d survivors=%d p_finish=%.4f "
                "credit_per_weighted_token=%.4f credit_per_work=%.4f alternative=%s",
                chain.contract.chain_id, reason, seq.get_output_len(), estimate.donors,
                estimate.probability, estimate.credit_per_weighted_token, estimate.credit_per_work,
                alternative,
            )
            self._terminate({sg.request_id: (sg, reason, seq.get_prompt_len())})
            return True
        return False

    @staticmethod
    def _workflow_view(sg):
        seq = _primary_seq(sg)
        return RequestView(
            sg.request_id,
            seq.get_prompt_len(),
            seq.get_output_len(),
            seq.data.get_num_computed_tokens(),
            sg.sampling_params.max_tokens,
            sg.arrival_time,
        )

    def _workflow_kv_alloc_and_growth(self, sg, view):
        seq = _primary_seq(sg)
        try:
            bt = self.block_manager.get_block_table(seq)
            allocated = len(bt)
        except Exception as exc:
            # Treat an unknown allocation state as a scheduler error.  Using
            # zero here makes the planner believe that the request owns no KV
            # blocks and can silently over-admit new work past the KV cap.
            raise RuntimeError(
                f"failed to inspect KV blocks for request {sg.request_id}"
            ) from exc
        lookahead = self.workflow_planner.lookahead_blocks(view, self.block_size)
        return allocated, max(0, lookahead - allocated)

    def add_seq_group(self, seq_group):
        now = time.monotonic()
        xargs = REQUEST_XARGS.get(seq_group.request_id) or {}
        if "ours1" in xargs:
            try:
                member = Member.parse(xargs["ours1"])
                if max(member.widths) > self.max_num_active_reqs:
                    raise ValueError("workflow width exceeds max active requests")
                max_tok = seq_group.sampling_params.max_tokens
                if member.generation_caps and member.generation_caps[member.stage] != max_tok:
                    raise ValueError("current stage cap does not match max_tokens")
                self.workflow_planner.register(
                    seq_group.request_id, member, now=now, wall_now=time.time()
                )
            except ValueError as exc:
                err = str(exc)
                if err not in self._workflow_invalid_metadata:
                    self._workflow_invalid_metadata.add(err)
                    logger.warning("Ignoring invalid Ours1 metadata: %s", err)
        super().add_seq_group(seq_group)

    def _retire_seq_group(self, sg, *, aborted=False):
        rid = sg.request_id
        if aborted:
            for seq in sg.get_seqs():
                if not seq.is_finished():
                    seq.status = SequenceStatus.FINISHED_ABORTED
            self._clear_rescue(rid)
        self._workflow_dispatched.discard(rid)
        seq = _primary_seq(sg)
        if seq is not None:
            succeeded = (not aborted) and (seq.status in SUCCESS_STATUSES)
            if not succeeded:
                self._clear_rescue(rid)
            if succeeded and self._rescue is not None and self._rescue["group"].request_id == rid:
                self._clear_rescue(rid, "rescue_completed")
            self.workflow_planner.finish(
                rid,
                succeeded=succeeded,
                prompt=seq.get_prompt_len(),
                generated=seq.get_output_len(),
                now=time.monotonic(),
            )

    def _on_finished(self, sg):
        super()._on_finished(sg)
        self._retire_seq_group(sg)

    def abort_seq_group(self, request_id):
        rids = {request_id} if isinstance(request_id, str) else set(request_id)
        aborted = {
            sg.request_id: sg
            for q in (self.waiting, self.running, self.swapped)
            for sg in q
            if sg.request_id in rids
        }
        if self._rescue is not None and self._rescue["group"].request_id in rids:
            aborted.setdefault(self._rescue["group"].request_id, self._rescue["group"])
        super().abort_seq_group(rids)
        for sg in aborted.values():
            self._retire_seq_group(sg, aborted=True)

    def _native_schedule(self):
        started = time.monotonic()
        try:
            return super().schedule()
        finally:
            self._ablation_metrics["native_calls"] += 1
            self._ablation_metrics["native_time"] += time.monotonic() - started

    def _schedule_visible_waiting(self, visible, token_seconds):
        # Consult only the physical waiting queue. Cached plans cannot revive
        # a retired request, or expose every hidden group via drain_all.
        saved = self.waiting
        if self.native_visibility == "all":
            visible = tuple(sg.request_id for sg in saved)
        waiting = {sg.request_id: sg for sg in saved}
        admitted = {}
        now = time.monotonic()
        for rid in visible:
            sg = waiting.get(rid)
            if sg is None or sg.is_finished():
                continue
            entry = self.workflow_planner.bindings.get(rid)
            if entry is not None:
                member, chain = entry
                if chain.failed or chain.deadline <= now:
                    continue
                if member.ttft_slo_s is not None and not self.workflow_planner.latency_fits(
                    member, chain, self._workflow_view(sg), now, token_seconds
                ):
                    continue
            admitted[rid] = sg
        metrics = self._ablation_metrics
        metrics["waiting_sum"] += len(saved)
        metrics["waiting_max"] = max(metrics["waiting_max"], len(saved))
        metrics["visible_sum"] += len(admitted)
        metrics["visible_max"] = max(metrics["visible_max"], len(admitted))
        self.waiting = deque(admitted.values())
        try:
            return self._native_schedule()
        finally:
            cur, self.waiting = self.waiting, saved
            # Native preemption can insert new recompute requests at the front.
            self.waiting = _restore_waiting(saved, cur, admitted)

    def schedule(self):
        step_start = time.monotonic()
        self.current_step += 1

        # Observe decode progress from the previous step (after V0 output processing).
        if self._workflow_decode_sample is not None:
            prev_start, prev_ready = self._workflow_decode_sample
            self._workflow_decode_sample = None
            elapsed = step_start - prev_start
            progressed = sum(
                (_primary_seq(sg).get_output_len() > before)
                for sg, before in prev_ready
            )
            self._workflow_decode_clock.observe(elapsed, len(prev_ready), progressed)

        if self._rescue is not None:
            if self._rescue["expires_at"] <= step_start:
                self._stop_rescue("rescue_expired")
            elif self._rescue["group"] in self.running and (self.waiting or self.swapped):
                self._stop_rescue("rescue_preempted")

        self._expire_requests(step_start)
        replan = (self.recheck_throughput or self.tail_control) and self._recheck_running(step_start)
        running = tuple(self.running)
        running_ids = {sg.request_id for sg in running}
        decode = tuple(
            (sg, _primary_seq(sg).get_output_len())
            for sg in running
            if not sg.is_prefill() and _primary_seq(sg).get_output_len() > 0
        )
        planned_waiting = bool(self.workflow_planner.bindings and self.waiting)
        slots = max(0, self.max_num_active_reqs - len(running) - len(self.swapped))
        rescue_only = self._rescue is not None and not (self.waiting or self.running or self.swapped)

        if rescue_only:
            saved = self.waiting
            self.waiting = deque((self._rescue["group"],))
            try:
                out = self._native_schedule()
            finally:
                self.waiting = saved
        elif not planned_waiting:
            out = self._native_schedule()
        elif slots == 0:
            self._workflow_plan = Plan(())
            out = self._schedule_visible_waiting((), self._workflow_decode_clock.estimate())
        else:
            now = time.monotonic() if replan else step_start
            active_waiting = tuple(self.waiting)
            active_ids = tuple(sg.request_id for sg in active_waiting)
            native_free = self.block_manager.get_num_free_gpu_blocks()
            seconds = self._workflow_decode_clock.estimate()
            signature = (active_ids, tuple(sg.request_id for sg in running),
                         slots, self.workflow_planner.epoch)
            cooldown_ready = (
                self.current_step - self._workflow_last_plan_step >= self._workflow_plan_cooldown
            )
            has_unplanned_arrival = (
                self._workflow_last_planned_waiting is None
                or not set(active_ids).issubset(self._workflow_last_planned_waiting)
            )
            if "D" in self.policy_flags and refill_due(
                    slots, seconds, self.current_step - self._workflow_last_plan_step,
                    has_unplanned_arrival):
                cooldown_ready = True
            has_unplanned_latency = False
            if has_unplanned_arrival:
                prev_wait = self._workflow_last_planned_waiting or frozenset()
                bindings = self.workflow_planner.bindings
                for rid in active_ids:
                    if rid not in prev_wait:
                        ent = bindings.get(rid)
                        if ent is not None and ent[0].ttft_slo_s is not None:
                            has_unplanned_latency = True
                            break
            latency_cooldown_ready = (
                has_unplanned_latency
                and self.current_step - self._workflow_last_plan_step >= 3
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
                replan or signature != self._workflow_signature
                or now >= self._workflow_plan.refresh_at
                or kv_trigger
                or fit_retry
                or latency_cooldown_ready
            )
            if need_plan:
                active_set = set(active_ids)
                pending_visible = tuple(
                    rid for rid in self._workflow_plan.visible
                    if rid in active_set
                )
                empty_trigger = not running
                time_trigger = now >= self._workflow_plan.refresh_at
                allow_fit = (
                    replan or empty_trigger
                    or (kv_trigger and (cooldown_ready or not self.workflow_planner.standby))
                    or time_trigger
                    or fit_retry
                    or latency_cooldown_ready
                    or (has_unplanned_arrival and cooldown_ready)
                    or standby_exhausted
                    or (not self.workflow_planner.standby and cooldown_ready)
                )
                if not allow_fit and pending_visible:
                    # Under V0 chunked prefill (mbt=512), a single step can admit at most
                    # one prefill from an approved cohort/batch. Retain remaining approved
                    # visible requests across cooldown steps rather than wiping them.
                    self._workflow_plan = replace(
                        self._workflow_plan, visible=pending_visible, fit_ran=False,
                    )
                    self._workflow_signature = signature
                    self._workflow_native_free = native_free
                else:
                    running_views = [self._workflow_view(sg) for sg in running]
                    running_reserved = 0
                    growth = 0
                    for sg, view in zip(running, running_views):
                        alloc, gr = self._workflow_kv_alloc_and_growth(sg, view)
                        running_reserved += alloc + gr
                        growth += gr
                    phys_free = max(0, native_free - growth)
                    stage0_free = (
                        self._stage0_capacity(phys_free, running_reserved)
                        if self._workflow_stage0_kv_cap_blocks is not None
                        else None
                    )
                    reuse_standby = not replan and (not has_unplanned_arrival or not allow_fit)
                    self._workflow_plan = self.workflow_planner.plan(
                        [self._workflow_view(sg) for sg in active_waiting],
                        running_views, slots=slots, free_blocks=phys_free,
                        block_size=self.block_size, now=now, token_seconds=seconds,
                        reuse_standby=reuse_standby, allow_fit=allow_fit,
                        stage0_free_blocks=stage0_free,
                    )
                    self._workflow_signature = signature
                    self._workflow_native_free = native_free
                    metrics = self._ablation_metrics
                    metrics["kv_deferred"] += bool(self._workflow_plan.kv_deferred)
                    if stage0_free is not None:
                        metrics["cap_steps"] += 1
                        current_min = metrics["cap_free_min"]
                        metrics["cap_free_min"] = stage0_free if current_min is None else min(current_min, stage0_free)
                    if self._workflow_plan.fit_ran:
                        self._workflow_last_plan_step = self.current_step
                        self._workflow_last_planned_waiting = frozenset(active_ids)
                        self._workflow_standby_filtered = self._workflow_plan.standby_filtered
                    elif self._workflow_last_planned_waiting is not None:
                        admitted_now = (
                            set(self._workflow_plan.fast_track)
                            | set(self._workflow_plan.standby_refill)
                        )
                        if admitted_now:
                            self._workflow_last_planned_waiting = (
                                self._workflow_last_planned_waiting | admitted_now
                            )
            out = self._schedule_visible_waiting(self._workflow_plan.visible, seconds)

        scheduler_outputs = out[1]
        for sg in scheduler_outputs.ignored_seq_groups:
            self._on_finished(sg)
        min_decode_batch = min(4, self.max_num_active_reqs)
        if len(decode) >= min_decode_batch and scheduler_outputs.scheduled_seq_groups:
            self._workflow_decode_sample = (step_start, decode)

        # Record first dispatch for newly admitted requests.
        dispatch_at = None
        for ssg in scheduler_outputs.scheduled_seq_groups:
            rid = ssg.seq_group.request_id
            if rid not in running_ids and rid not in self._workflow_dispatched:
                self._workflow_dispatched.add(rid)
                if self._rescue is not None and rid == self._rescue["group"].request_id:
                    self._ablation_metrics["rescue_scheduled"] += 1
                    logger.info("Ours rescue request=%s scheduled", rid)
                if rid in self.workflow_planner.bindings:
                    if dispatch_at is None:
                        dispatch_at = time.monotonic()
                    if self.trace_fit:
                        member, _ = self.workflow_planner.bindings[rid]
                        logger.info(
                            "FIT_DISPATCH %s %d %d %.8f %.8f",
                            member.chain_id, member.stage, member.member,
                            dispatch_at, self._workflow_decode_clock.estimate(),
                        )
                    self.workflow_planner.record_dispatch(
                        rid, self._workflow_plan.admitted_scores.get(rid), now=dispatch_at
                    )
        metrics = self._ablation_metrics
        metrics["schedule_time"] += time.monotonic() - step_start
        if self.current_step % 1000 == 0:
            logger.info("Policy counts fill=%d risk_deferrals=%d",
                        self.workflow_planner.fill_count, self.workflow_planner.risk_deferrals)
            native_calls = max(1, metrics["native_calls"])
            logger.info(
                "Ours ablation metrics step=%d total_s=%.3f native_s=%.3f native_calls=%d "
                "waiting_avg=%.1f waiting_max=%d visible_avg=%.1f visible_max=%d "
                "expired_running=%d expired_waiting=%d kv_deferred=%d cap_steps=%d cap_free_min=%s",
                self.current_step, metrics["schedule_time"], metrics["native_time"],
                metrics["native_calls"], metrics["waiting_sum"] / native_calls,
                metrics["waiting_max"], metrics["visible_sum"] / native_calls,
                metrics["visible_max"], metrics["expired_running"], metrics["expired_waiting"],
                metrics["kv_deferred"], metrics["cap_steps"], metrics["cap_free_min"],
            )
        return out
