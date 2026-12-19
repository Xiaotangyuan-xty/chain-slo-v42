"""Frozen v3-A on the JITServe fork (ef3ab0c), using its /generate and native stop path."""
import inspect
import json
import os
from pathlib import Path

from vllm.core.scheduler import Scheduler
from vllm.engine import llm_engine
from vllm.outputs import RequestOutputFactory

from ours1.v1_policy import Member
from v0_scheduler import REQUEST_XARGS, V0ChainScheduler


class ArtifactChainScheduler(V0ChainScheduler):
    _init_domain_agnostic = True
    _init_v3 = {"mode": "a"}
    _init_kv_knee_cap_ratio = 1.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The fork sorts visible prefills twice. Stable ties preserve the
        # planner's order while retaining the fork's native scheduling path.
        self.policy.get_priority = lambda group: (0, 0)

    def add_seq_group(self, group):
        rid = group.request_id
        info = group.request_info
        if not hasattr(info, "ours_contract"):
            raise ValueError("Ours requires an explicit scheduling contract")
        REQUEST_XARGS[rid] = {"ours1": info.ours_contract}
        try:
            super().add_seq_group(group)
        finally:
            REQUEST_XARGS.pop(rid, None)
        if rid not in self.workflow_planner.bindings:
            self.abort_seq_group(rid)
            raise ValueError("Ours contract rejected during planner registration")

    def _delete_policy_group(self, group):
        if group in self.policy.seq_group_dict.get(group.collection_id, ()):
            self.policy.delete_seq_group(group)

    def abort_seq_group(self, request_id):
        ids = {request_id} if isinstance(request_id, str) else set(request_id)
        # The fork deletes policy entries on finish, but skips them on abort.
        for queue in (self.running, self.waiting, self.swapped):
            for group in queue:
                if group.request_id in ids:
                    self._delete_policy_group(group)
        super().abort_seq_group(ids)

    def _on_finished(self, seq_group):
        self._delete_policy_group(seq_group)
        super()._on_finished(seq_group)

    def _retire_seq_group(self, seq_group, *, aborted=False):
        self._delete_policy_group(seq_group)
        super()._retire_seq_group(seq_group, aborted=aborted)


def deliver_expired(frontend, virtual_engine):
    engine = frontend.engine
    pending = engine.scheduler[virtual_engine].expired_groups
    if not pending:
        return
    outputs = []
    for group, reason, computed in pending:
        output = RequestOutputFactory.create(group, engine.seq_id_to_seq_group, use_cache=False)
        if not output or not output.finished or len(output.outputs) != 1:
            raise RuntimeError("missing terminal request output")
        output.outputs[0].stop_reason = reason
        output.computed_prompt_tokens = computed
        outputs.append(output)
    pending.clear()
    frontend.process_request_outputs(outputs)


def install_ours(server, repo):
    if Path(inspect.getfile(Scheduler)).resolve() != repo / "third_party/vllm/vllm/core/scheduler.py":
        raise RuntimeError("Ours requires JITServe's scheduler module")
    ArtifactChainScheduler._init_costs = json.loads(
        os.environ.get("OURS_ARTIFACT_COSTS", "null")
    )
    ArtifactChainScheduler._init_fit_path = os.environ["OURS_ARTIFACT_FIT"]
    ArtifactChainScheduler._init_ablation = os.environ.get("OURS_ARTIFACT_KV_ABLATION", "full")
    ArtifactChainScheduler._init_v3 = {"mode": os.environ.get("OURS_ARTIFACT_V3", "a")}
    ArtifactChainScheduler._init_kv_knee_cap_ratio = float(os.environ.get("OURS_ARTIFACT_KV_CAP_RATIO", "1.0"))
    ArtifactChainScheduler._init_planner_ablation = os.environ.get("OURS_ARTIFACT_PLANNER", "full")
    ArtifactChainScheduler._init_expiry_mode = os.environ.get("OURS_ARTIFACT_EXPIRY", "both")
    ArtifactChainScheduler._init_native_visibility = os.environ.get("OURS_ARTIFACT_VISIBILITY", "planner")
    ArtifactChainScheduler._init_fast_track = os.environ.get("OURS_ARTIFACT_FAST_TRACK", "0") == "1"
    ArtifactChainScheduler._init_latency_tbt_gate = os.environ.get("OURS_ARTIFACT_LATENCY_TBT_GATE", "clock") == "clock"
    ArtifactChainScheduler._init_idle_rescue = os.environ.get("OURS_ARTIFACT_IDLE_RESCUE", "0") == "1"
    ArtifactChainScheduler._init_rescue_ttl_seconds = float(os.environ.get("OURS_ARTIFACT_RESCUE_TTL", "60"))
    original_info = server._build_request_info
    original_drop = server._is_dropped
    original_create = server.AsyncLLMEngine.from_engine_args
    original_step = server.AsyncLLMEngine.engine_step
    original_init = llm_engine.LLMEngine.__init__

    def build_info(body, client_id):
        contract = body.pop("ours1")
        member = Member.parse(contract)
        info, prompt = original_info(body, client_id)
        if (member.stage, member.member, member.request_type) != (
            info.stage_id, info.request_id, int(info.request_type)
        ):
            raise ValueError("workflow member differs from /generate metadata")
        if member.request_type == 2 and (
            tuple(body["requests_per_stage"]) != member.widths or body["num_stages"] != len(member.widths)
        ):
            raise ValueError("workflow topology differs from /generate metadata")
        info.ours_contract = contract
        # real_output_len is already bound by RequestInfo for native stopping.
        # Never expose it as the predicted length to the scheduling policy.
        info.output_len = server.DEFAULT_PREDICTION_LENGTH
        return info, prompt

    def is_dropped(output):
        # Preserve a zero-token expiry as an audited abort, not HTTP 503.
        return not hasattr(output, "computed_prompt_tokens") and original_drop(output)

    def create(engine_args, *args, **kwargs):
        engine_args.max_model_len = int(os.environ["OURS_ARTIFACT_CONTEXT"])
        return original_create(engine_args, *args, **kwargs)

    def init(engine, model_config, *args, **kwargs):
        ArtifactChainScheduler._init_model_config = model_config
        previous = llm_engine.Scheduler
        llm_engine.Scheduler = ArtifactChainScheduler
        try:
            original_init(engine, model_config, *args, **kwargs)
        finally:
            llm_engine.Scheduler = previous

    async def step(frontend, virtual_engine):
        running = await original_step(frontend, virtual_engine)
        deliver_expired(frontend, virtual_engine)
        return running or frontend.engine.scheduler[virtual_engine]._rescue is not None

    server._build_request_info = build_info
    server._is_dropped = is_dropped
    server.AsyncLLMEngine.from_engine_args = staticmethod(create)
    server.AsyncLLMEngine.engine_step = step
    llm_engine.LLMEngine.__init__ = init


def verify_ours(server, scheduler, checker, original_stop):
    fit = scheduler.workflow_planner.forecaster
    ablation = os.environ.get("OURS_ARTIFACT_KV_ABLATION", "full")
    expected_bw, expected_cap = scheduler.ABLATION_FLAGS[ablation]
    v3_mode = os.environ.get("OURS_ARTIFACT_V3", "a")
    planner = os.environ.get("OURS_ARTIFACT_PLANNER", "full")
    myopic = planner == "myopic_stage"
    expected_future = {
        "include_future_work": planner != "no_future_work" and not myopic,
        "include_future_critical": planner != "no_future_critical" and not myopic,
        "include_future_credit": planner != "no_future_credit" and not myopic,
    }
    valid = (
        isinstance(scheduler, ArtifactChainScheduler)
        and scheduler.policy_flags == os.environ.get("OURS_POLICY_FLAGS", "")
        and checker.maybe_stop_sequence is original_stop
        and scheduler.ablation == ablation
        and scheduler.kv_bw_work_enabled is expected_bw
        and scheduler.kv_knee_cap_enabled is expected_cap
        and scheduler.kv_knee_cap_ratio == float(os.environ.get("OURS_ARTIFACT_KV_CAP_RATIO", "1.0"))
        and scheduler.v3["mode"] == v3_mode
        and fit.domain_agnostic and not fit.urgency_lambda
        and fit.adaptive_throughput is ("a" in v3_mode)
        and scheduler.recheck_throughput is ("b" in v3_mode)
        and scheduler.require_replacement is ("c" in v3_mode)
        and scheduler.planner_ablation == planner
        and scheduler.expiry_mode == os.environ.get("OURS_ARTIFACT_EXPIRY", "both")
        and scheduler.native_visibility == os.environ.get("OURS_ARTIFACT_VISIBILITY", "planner")
        and scheduler.workflow_planner.fast_track is (os.environ.get("OURS_ARTIFACT_FAST_TRACK", "0") == "1")
        and fit.latency_tbt_gate is (os.environ.get("OURS_ARTIFACT_LATENCY_TBT_GATE", "clock") == "clock")
        and scheduler.idle_rescue is (os.environ.get("OURS_ARTIFACT_IDLE_RESCUE", "0") == "1")
        and scheduler.rescue_ttl_seconds == float(os.environ.get("OURS_ARTIFACT_RESCUE_TTL", "60"))
        and all(getattr(fit, key) is value for key, value in expected_future.items())
        and not server.use_prediction and not server.use_graph_matching
        and not server.use_online_refinement
    )
    if not valid:
        raise RuntimeError("Ours ablation artifact binding failed")
    costs = scheduler._init_costs
    effective = {key: fit.model[key] for key in costs} if costs is not None else None
    return dict(costs=effective, policy_flags=scheduler.policy_flags, backend="jitserve", native_stop=True, v3=scheduler.v3,
                ablation=scheduler.ablation, planner_ablation=planner,
                expiry_mode=scheduler.expiry_mode, native_visibility=scheduler.native_visibility,
                fast_track=scheduler.workflow_planner.fast_track,
                latency_tbt_gate=fit.latency_tbt_gate,
                idle_rescue=scheduler.idle_rescue, rescue_ttl_seconds=scheduler.rescue_ttl_seconds,
                domain_agnostic=fit.domain_agnostic, urgency_lambda=fit.urgency_lambda,
                kv_bw_work_enabled=scheduler.kv_bw_work_enabled,
                kv_knee_cap_enabled=scheduler.kv_knee_cap_enabled,
                kv_knee_cap_ratio=scheduler.kv_knee_cap_ratio,
                kv_parity_tokens=scheduler.kv_parity_tokens,
                kv_bw_crossover=scheduler.kv_bw_crossover,
                stage0_kv_cap_blocks=scheduler._workflow_stage0_kv_cap_blocks,
                **expected_future,
                fit_sha256=scheduler.fit_sha256, legacy_single_bos=fit.legacy_single_bos)
