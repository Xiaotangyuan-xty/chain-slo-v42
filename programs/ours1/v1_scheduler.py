"""Ours1 admission scheduler for the pinned vLLM 0.34.0 V1 backend."""

from collections import deque
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import statistics
import time

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import RequestStatus

from .chain_forecast import StageForecaster
from .v1_policy import Member, Plan, RequestView, WorkflowPlanner
from .v1_replay import ReplayScheduler


logger = logging.getLogger(__name__)
DEFAULT_FIT = Path(__file__).resolve().parents[2] / "assets" / "OURS1_FIT_MODEL.json"


class ChainScheduler(ReplayScheduler):
    """Select visible waiting cohorts; leave execution and preemption to V1."""

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        scheduler = vllm_config.scheduler_config
        model = vllm_config.model_config
        if scheduler.async_scheduling is not False or scheduler.policy != "fcfs":
            raise ValueError("Ours1 V1 requires --no-async-scheduling and FCFS")
        parallel = vllm_config.parallel_config
        if parallel.world_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError("Ours1 V1 supports only a single GPU/engine")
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
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        fit = StageForecaster.load(Path(os.environ.get("OURS1_FIT_PATH", DEFAULT_FIT)))
        if not fit.records:
            raise ValueError("Ours1 V1 requires a nonempty frozen FIT bank")
        self.workflow_planner = WorkflowPlanner(fit)
        self._workflow_plan = Plan(())
        self._workflow_signature = None
        self._workflow_native_free = 0
        self._workflow_allow_preemption = os.environ.get("OURS1_V1_PREEMPTION", "0") == "1"
        self._workflow_rebalance_pending = False
        self._workflow_last_displacement = -15
        self._workflow_decode_dispatch = None
        self._workflow_decode_steps = deque(maxlen=32)
        self._workflow_invalid_metadata = set()
        audit_path = os.environ.get("OURS1_V1_SMOKE_AUDIT")
        self._workflow_audit = Path(audit_path) if audit_path else None
        self._workflow_audit_dispatched = set()
        logger.info("Ours1 V1 scheduler: %d frozen FIT records, sha256=%s",
                    fit.active_fit_record_count, fit.fit_sha256)
        self._audit("init", fit_sha256=fit.fit_sha256, fit_records=fit.active_fit_record_count)

    def _audit(self, event, **fields):
        if self._workflow_audit is not None:
            with self._workflow_audit.open("a", encoding="utf-8") as stream:
                json.dump(dict(event=event, **fields), stream)
                stream.write("\n")

    def add_request(self, request):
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
                    request.request_id, member, now=time.monotonic(), wall_now=time.time()
                )
                if self._workflow_allow_preemption and len(self.running) >= self.max_num_active_reqs:
                    self._workflow_rebalance_pending = True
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

    @staticmethod
    def _workflow_view(request):
        return RequestView(
            request.request_id, request.num_prompt_tokens,
            request.num_output_tokens, request.num_computed_tokens,
            request.max_tokens, request.arrival_time,
        )

    def _workflow_displace(self, waiting, running, native_free, now, token_seconds):
        """Use V1's native preemption path, with no same-step victim resume."""
        running_views = [self._workflow_view(r) for r in running]
        native_blocks = {
            r.request_id: len(self.kv_cache_manager.get_block_ids(r.request_id)[0])
            for r in running_views
        }
        growth = sum(max(
            0, self.workflow_planner.lookahead_blocks(r, self.block_size) - native_blocks[r.request_id],
        ) for r in running_views)
        move = self.workflow_planner.propose_displacement(
            [self._workflow_view(r) for r in waiting], running_views,
            native_blocks=native_blocks, free_blocks=native_free - growth,
            block_size=self.block_size, now=now, token_seconds=token_seconds,
        )
        if move is None:
            return
        by_id = {r.request_id: r for r in running}
        victims = [by_id[rid] for rid in move.victims]
        if not all(self._request_blocks_can_be_freed(r) and r.num_in_flight_tokens == 0 for r in victims):
            return
        victims_set = set(move.victims)
        self.running = [r for r in self.running if r.request_id not in victims_set]
        for r in victims:
            self._preempt_request(r, now)
        self._workflow_plan = replace(
            self._workflow_plan, visible=move.replacement,
            admitted_scores=dict.fromkeys(move.replacement, move.replacement_score),
        )
        # Force a refresh after V1 consumed/partially consumed the replacement.
        self._workflow_signature = None
        self._workflow_last_displacement = self.current_step
        self._audit("replacement", victims=move.victims, replacement=move.replacement,
                    effective_score=move.effective_score, victim_floor=move.victim_floor)

    def schedule(self, throttle_prefills=False):
        self._workflow_decode_dispatch = None
        running = tuple(self.running)
        decode = {
            r.request_id for r in running
            if r.num_computed_tokens >= r.num_prompt_tokens
        }
        if not self.workflow_planner.bindings or not self.waiting:
            output = super().schedule(throttle_prefills)
        else:
            waiting = tuple(self.waiting)
            waiting_ids = tuple(r.request_id for r in waiting)
            slots = max(0, self.max_num_active_reqs - len(running)
                        - self.num_waiting_for_streaming_input)
            now = time.monotonic()
            signature = (waiting_ids, tuple(r.request_id for r in running),
                         slots, self.workflow_planner.epoch)
            native_free = self.kv_cache_manager.block_pool.get_num_free_blocks()
            steps = self._workflow_decode_steps
            seconds = statistics.median(steps) if len(steps) >= 8 else 0.05
            if (
                signature != self._workflow_signature or now >= self._workflow_plan.refresh_at
                or (self._workflow_plan.kv_deferred and native_free > self._workflow_native_free)
            ):
                running_views = [self._workflow_view(r) for r in running]
                # Native KV is already allocated for the running set. Charge
                # only its upcoming growth against the unallocated pool.
                growth = sum(max(
                    0, self.workflow_planner.lookahead_blocks(r, self.block_size)
                    - len(self.kv_cache_manager.get_block_ids(r.request_id)[0]),
                ) for r in running_views)
                fit_stats = self.workflow_planner.forecaster.stats
                before = fit_stats["estimate_calls"]
                old_waiting = self._workflow_signature[0] if self._workflow_signature is not None else ()
                self._workflow_plan = self.workflow_planner.plan(
                    [self._workflow_view(r) for r in waiting],
                    running_views, slots=slots, free_blocks=max(0, native_free - growth),
                    block_size=self.block_size, now=now, token_seconds=seconds,
                    reuse_standby=set(waiting_ids).issubset(old_waiting),
                )
                self._workflow_signature = signature
                self._workflow_native_free = native_free
                if self._workflow_audit is not None:
                    visible = set(self._workflow_plan.visible)
                    self._audit("plan", visible=self._workflow_plan.visible,
                                hidden=[rid for rid in waiting_ids if rid not in visible],
                                fit_estimates=fit_stats["estimate_calls"] - before,
                                native_free=native_free, running_growth=growth, slots=slots,
                                fast_track=self._workflow_plan.fast_track,
                                handoff_reserved=self._workflow_plan.handoff_reserved,
                                standby_refill=self._workflow_plan.standby_refill)
            if slots > 0:
                self._workflow_rebalance_pending = False
            elif (
                self._workflow_rebalance_pending and not throttle_prefills
                and self.pause_state == PauseState.UNPAUSED
                and self.current_step - self._workflow_last_displacement >= 15
            ):
                self._workflow_rebalance_pending = False
                self._workflow_displace(waiting, running, native_free, now, seconds)
                waiting = tuple(self.waiting)
                waiting_ids = tuple(r.request_id for r in waiting)
            if self._workflow_plan.visible == waiting_ids:
                output = super().schedule(throttle_prefills)
            else:
                by_id = {r.request_id: r for r in waiting}
                visible = self._workflow_plan.visible
                hidden = set(waiting_ids) - set(visible)
                self.waiting.clear()
                self.waiting.extend(by_id[rid] for rid in visible)
                try:
                    output = super().schedule(throttle_prefills)
                finally:
                    # Preserve native reinserts (e.g. preemptions) and restore
                    # only requests still in the ordinary WAITING queue.
                    remaining = {r.request_id for r in self.waiting}
                    inserted = [r for r in self.waiting if r.request_id not in by_id]
                    self.waiting.clear()
                    self.waiting.extend(inserted)
                    self.waiting.extend(
                        r for r in waiting if r.request_id in remaining or (
                            r.request_id in hidden
                            and self.requests.get(r.request_id) is r and not r.is_finished()
                        )
                    )
        if output.num_scheduled_tokens and all(
            rid in decode and count == 1 for rid, count in output.num_scheduled_tokens.items()
        ):
            self._workflow_decode_dispatch = time.monotonic()
        for request in output.scheduled_new_reqs:
            rid = request.req_id
            self.workflow_planner.record_dispatch(rid, self._workflow_plan.admitted_scores.get(rid))
        if self._workflow_audit is not None:
            fast = set(self._workflow_plan.fast_track)
            refill = set(self._workflow_plan.standby_refill)
            for rid in output.num_scheduled_tokens:
                if rid in self.workflow_planner.bindings and rid not in self._workflow_audit_dispatched:
                    self._workflow_audit_dispatched.add(rid)
                    path = "fast_track" if rid in fast else "standby_refill" if rid in refill else "planned"
                    self._audit("first_dispatch", request_id=rid, path=path)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if self._workflow_decode_dispatch is not None:
            duration = time.monotonic() - self._workflow_decode_dispatch
            self._workflow_decode_steps.append(max(0.002, min(0.2, duration)))
            self._workflow_decode_dispatch = None
        return super().update_from_output(scheduler_output, model_runner_output)

    def _free_request(self, request, delay_free_blocks=False):
        result = super()._free_request(request, delay_free_blocks=delay_free_blocks)
        bound = request.request_id in self.workflow_planner.bindings
        self.workflow_planner.finish(
            request.request_id,
            succeeded=request.status in (
                RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED,
            ),
            prompt=request.num_prompt_tokens, generated=request.num_output_tokens,
            now=time.monotonic(),
        )
        self._workflow_audit_dispatched.discard(request.request_id)
        if bound:
            self._audit("finish", request_id=request.request_id, status=request.status.name,
                        output_tokens=request.num_output_tokens)
        return result
