"""Vanilla vLLM V0 (0.6.3.post2) scheduler adapter reusing Ours v2 core policy."""

from collections import OrderedDict, deque
from dataclasses import replace
import heapq
import logging
import math
from pathlib import Path
import time

from vllm.core.scheduler import Scheduler
from vllm.sequence import SequenceStatus

from ours1.chain_forecast import StageForecaster
from ours1.decode_clock import DecodeProgressClock
from ours1.qwen3_moe_profile import active_mlp_params_per_layer, resident_mlp_params_per_layer
from ours1.v1_policy import Member, Plan, RequestView, WorkflowPlanner


logger = logging.getLogger(__name__)
SUCCESS_STATUSES = (
    SequenceStatus.FINISHED_STOPPED,
    SequenceStatus.FINISHED_LENGTH_CAPPED,
)

# In-process side tables (safe because V0 server runs with --disable-frontend-multiprocessing).
REQUEST_XARGS = {}
SEQ_TARGET = {}


def _primary_seq(seq_group):
    seqs = seq_group.get_seqs()
    return seqs[0] if seqs else None


class V0ReplayScheduler(Scheduler):
    """Native upstream V0 FCFS scheduler with exact-length replay target binding only."""

    def add_seq_group(self, seq_group):
        xargs = REQUEST_XARGS.pop(seq_group.request_id, None) or {}
        target = xargs.get("ours1_replay_target")
        if target is not None:
            for seq in seq_group.get_seqs():
                SEQ_TARGET[seq.seq_id] = int(target)
        super().add_seq_group(seq_group)

    def _clear_targets(self, seq_group):
        for seq in seq_group.get_seqs():
            SEQ_TARGET.pop(seq.seq_id, None)

    def free_finished_seq_groups(self):
        finished = [sg for sg in self.running if sg.is_finished()] + list(self._async_stopped)
        super().free_finished_seq_groups()
        for sg in finished:
            self._clear_targets(sg)

    def abort_seq_group(self, request_id):
        rids = {request_id} if isinstance(request_id, str) else set(request_id)
        aborted = [
            sg
            for q in (self.waiting, self.running, self.swapped)
            for sg in q
            if sg.request_id in rids
        ]
        super().abort_seq_group(request_id)
        for sg in aborted:
            self._clear_targets(sg)


class V0ChainScheduler(V0ReplayScheduler):
    """Ours v2 (Patch BW-WS) admission scheduler on vanilla upstream vLLM V0."""

    _init_model_config = None
    _init_fit_path = None
    _init_ablation = "full"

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
        self.kv_bw_work_enabled = enable_kv_bw_work
        self.kv_knee_cap_enabled = enable_kv_knee_cap

        model_config = self._init_model_config
        derived_crossover, kv_parity_tokens, kv_bw_profile = self._derive_kv_bw_params(
            model_config, cache_config, scheduler_config
        )
        self.kv_parity_tokens = kv_parity_tokens
        self.kv_bw_profile = kv_bw_profile
        self.kv_bw_crossover = derived_crossover if enable_kv_bw_work else None
        self._workflow_stage0_kv_cap_blocks = (
            max(1, int(kv_parity_tokens / (2.0 * self.block_size)))
            if enable_kv_knee_cap and kv_parity_tokens is not None
            else None
        )

        fit_path = Path(self._init_fit_path)
        fit = StageForecaster.load(
            fit_path,
            include_future_work=True,
            include_future_critical=True,
            include_future_credit=True,
            kv_bw_crossover=self.kv_bw_crossover,
        )
        if not fit.records:
            raise ValueError("Ours v2 V0 requires a nonempty frozen FIT bank")
        self.fit_sha256 = fit.fit_sha256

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
            fit, wide_hold_seconds=0.0, ablation="full",
            zombie_only=True, fast_track=False,
        )
        self._workflow_plan = Plan(())
        self._workflow_signature = None
        self._workflow_native_free = 0
        self._workflow_plan_cooldown = 15
        self._workflow_last_plan_step = -15
        self._workflow_last_planned_waiting = None
        self._workflow_standby_filtered = False
        self._workflow_decode_sample = None
        self._workflow_decode_clock = DecodeProgressClock()
        self._workflow_live_waiting = {}
        self._workflow_ordinary_waiting = OrderedDict()
        self._workflow_expiry_heap = []
        self._workflow_all_sgs = {}
        self._workflow_dispatched = set()
        self._workflow_invalid_metadata = set()

        logger.info(
            "Ours v2 V0 scheduler initialized: ablation=%s, kv_bw_work=%s, kv_knee_cap=%s, "
            "fit_records=%d, kv_bw_crossover=%s, stage0_kv_cap_blocks=%s, gpu_blocks=%d, "
            "block_size=%d, slots=%d, fit_sha256=%s",
            self.ablation,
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

    def _index_waiting_sg(self, sg, *, now=None, prepend=False):
        rid = sg.request_id
        entry = self.workflow_planner.bindings.get(rid)
        if entry is None:
            self._workflow_ordinary_waiting[rid] = sg
            if prepend:
                self._workflow_ordinary_waiting.move_to_end(rid, last=False)
            return
        _, chain = entry
        stamp = time.monotonic() if now is None else now
        if not chain.failed and chain.deadline > stamp:
            self._workflow_live_waiting[rid] = sg
            heapq.heappush(self._workflow_expiry_heap, (chain.deadline, rid))

    def _drop_indexed_waiting(self, rid):
        self._workflow_live_waiting.pop(rid, None)
        self._workflow_ordinary_waiting.pop(rid, None)

    def _active_waiting_snapshot(self, now, running_ids):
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
        all_sgs = self._workflow_all_sgs
        if self._workflow_ordinary_waiting:
            stale = []
            for rid, sg in self._workflow_ordinary_waiting.items():
                if all_sgs.get(rid) is not sg or sg.is_finished() or rid in running_ids:
                    stale.append(rid)
                else:
                    active.append(sg)
            for rid in stale:
                self._workflow_ordinary_waiting.pop(rid, None)
        if live:
            stale = []
            for rid, sg in live.items():
                entry = bindings.get(rid)
                if (
                    entry is None or entry[1].failed or entry[1].deadline <= now
                    or all_sgs.get(rid) is not sg or sg.is_finished() or rid in running_ids
                ):
                    stale.append(rid)
                else:
                    active.append(sg)
            for rid in stale:
                live.pop(rid, None)
        return active, tuple(sg.request_id for sg in active)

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
        except Exception:
            allocated = 0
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
        self._workflow_all_sgs[seq_group.request_id] = seq_group
        super().add_seq_group(seq_group)
        self._index_waiting_sg(seq_group, now=now, prepend=False)

    def _retire_seq_group(self, sg, *, aborted=False):
        rid = sg.request_id
        self._drop_indexed_waiting(rid)
        self._workflow_all_sgs.pop(rid, None)
        self._workflow_dispatched.discard(rid)
        seq = _primary_seq(sg)
        entry = self.workflow_planner.bindings.get(rid)
        if seq is not None:
            succeeded = (not aborted) and (seq.status in SUCCESS_STATUSES)
            self.workflow_planner.finish(
                rid,
                succeeded=succeeded,
                prompt=seq.get_prompt_len(),
                generated=seq.get_output_len(),
                now=time.monotonic(),
            )
        if entry is not None and entry[1].failed:
            for sibling_rid in entry[1].active.values():
                self._workflow_live_waiting.pop(sibling_rid, None)

    def free_finished_seq_groups(self):
        finished = [sg for sg in self.running if sg.is_finished()] + list(self._async_stopped)
        super().free_finished_seq_groups()
        for sg in finished:
            self._retire_seq_group(sg, aborted=False)

    def abort_seq_group(self, request_id):
        rids = {request_id} if isinstance(request_id, str) else set(request_id)
        aborted = [
            sg
            for q in (self.waiting, self.running, self.swapped)
            for sg in q
            if sg.request_id in rids
        ]
        super().abort_seq_group(request_id)
        for sg in aborted:
            self._retire_seq_group(sg, aborted=True)

    def _schedule_hidden_waiting(self):
        saved = self.waiting
        self.waiting = deque()
        try:
            return super().schedule()
        finally:
            inserted, self.waiting = self.waiting, saved
            for sg in reversed(inserted):
                self.waiting.appendleft(sg)
                self._index_waiting_sg(sg, prepend=True)

    def _schedule_visible_waiting(self):
        plan = self._workflow_plan
        if plan.drain_all:
            out = super().schedule()
            for ssg in out[1].scheduled_seq_groups:
                self._drop_indexed_waiting(ssg.seq_group.request_id)
            return out
        visible = plan.visible
        if not visible:
            return self._schedule_hidden_waiting()
        visible_sgs = []
        live = self._workflow_live_waiting
        ordinary = self._workflow_ordinary_waiting
        all_sgs = self._workflow_all_sgs
        for rid in visible:
            sg = live.get(rid) or ordinary.get(rid) or all_sgs.get(rid)
            if sg is not None and not sg.is_finished():
                visible_sgs.append(sg)
        if not visible_sgs:
            return self._schedule_hidden_waiting()
        visible_set = {sg.request_id for sg in visible_sgs}
        saved = self.waiting
        self.waiting = deque(visible_sgs)
        try:
            return super().schedule()
        finally:
            cur, self.waiting = self.waiting, saved
            remaining = {sg.request_id for sg in cur}
            inserted = [sg for sg in cur if sg.request_id not in visible_set]
            for sg in visible_sgs:
                if sg.request_id not in remaining:
                    try:
                        saved.remove(sg)
                    except ValueError:
                        pass
                    self._drop_indexed_waiting(sg.request_id)
            for sg in reversed(inserted):
                saved.appendleft(sg)
                self._index_waiting_sg(sg, prepend=True)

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

        running = tuple(self.running)
        running_ids = {sg.request_id for sg in running}
        decode = tuple(
            (sg, _primary_seq(sg).get_output_len())
            for sg in running
            if not sg.is_prefill() and _primary_seq(sg).get_output_len() > 0
        )
        planned_waiting = bool(self.workflow_planner.bindings and self.waiting)
        slots = max(0, self.max_num_active_reqs - len(running) - len(self.swapped))

        if not planned_waiting:
            out = super().schedule()
            if self._workflow_ordinary_waiting:
                for ssg in out[1].scheduled_seq_groups:
                    self._drop_indexed_waiting(ssg.seq_group.request_id)
        elif slots == 0:
            self._workflow_plan = Plan(())
            out = self._schedule_hidden_waiting()
        else:
            now = step_start
            active_waiting, active_ids = self._active_waiting_snapshot(now, running_ids)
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
                active_set = set(active_ids)
                pending_visible = tuple(
                    rid for rid in self._workflow_plan.visible
                    if rid in active_set
                )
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
                        min(phys_free, max(0, self._workflow_stage0_kv_cap_blocks - running_reserved))
                        if self._workflow_stage0_kv_cap_blocks is not None
                        else None
                    )
                    reuse_standby = (not has_unplanned_arrival) or (not allow_fit)
                    self._workflow_plan = self.workflow_planner.plan(
                        [self._workflow_view(sg) for sg in active_waiting],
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
                        admitted_now = (
                            set(self._workflow_plan.fast_track)
                            | set(self._workflow_plan.standby_refill)
                        )
                        if admitted_now:
                            self._workflow_last_planned_waiting = (
                                self._workflow_last_planned_waiting | admitted_now
                            )
            out = self._schedule_visible_waiting()

        scheduler_outputs = out[1]
        min_decode_batch = min(4, self.max_num_active_reqs)
        if len(decode) >= min_decode_batch and scheduler_outputs.scheduled_seq_groups:
            self._workflow_decode_sample = (step_start, decode)

        # Record first dispatch for newly admitted requests.
        dispatch_at = None
        for ssg in scheduler_outputs.scheduled_seq_groups:
            rid = ssg.seq_group.request_id
            if rid not in running_ids and rid not in self._workflow_dispatched:
                self._workflow_dispatched.add(rid)
                if rid in self.workflow_planner.bindings:
                    if dispatch_at is None:
                        dispatch_at = time.monotonic()
                    self.workflow_planner.record_dispatch(
                        rid, self._workflow_plan.admitted_scores.get(rid), now=dispatch_at
                    )
        return out
