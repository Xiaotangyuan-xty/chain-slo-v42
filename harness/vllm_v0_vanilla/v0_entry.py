"""Launch unmodified upstream vLLM V0 (0.6.3.post2) with native multiprocess frontend."""

from contextvars import ContextVar
import ctypes
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import uuid


CURRENT_XARGS = ContextVar("v0_vanilla_xargs", default=None)
PENDING_FRONTEND_XARGS = {}


def masked_uuids(expected_count):
    cuda = ctypes.CDLL("libcuda.so.1")
    visible = ctypes.c_int()
    assert cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(visible)) == 0
    assert visible.value == expected_count, (
        f"expected {expected_count} visible GPUs, got {visible.value}"
    )
    out = []
    for idx in range(expected_count):
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte * 16)()
        assert cuda.cuDeviceGet(ctypes.byref(device), idx) == 0
        assert cuda.cuDeviceGetUuid(ctypes.byref(raw), device) == 0
        out.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return tuple(out)


def _assert_vanilla_vllm(expected_vllm_root):
    assert "jitserve" not in sys.modules, "jitserve module must not be loaded"
    import vllm
    vllm_file = Path(inspect.getfile(vllm)).resolve()
    expected_root = Path(expected_vllm_root).resolve()
    assert vllm_file.is_relative_to(expected_root), (
        f"vllm imported from {vllm_file}, expected inside {expected_root}"
    )
    return vllm, vllm_file


def _send_expired_outputs(mp, factory):
    """End MP streams that native abort (normally client-initiated) leaves open."""
    pending = mp.engine.scheduler[0].expired_groups
    if not pending:
        return
    outputs = []
    for group, reason, computed in pending:
        result = factory.create(group, mp.engine.seq_id_to_seq_group, use_cache=False)
        if result is None or not result.finished or len(result.outputs) != 1:
            raise RuntimeError("expired replay request has no terminal output")
        result.outputs[0].stop_reason = reason
        result.computed_prompt_tokens = computed
        outputs.append(result)
    mp._send_outputs(outputs)
    pending.clear()


def _install_engine_hooks(mode, receipt_path, gpu_uuids_csv, expected_vllm_root, fit_path, frontend_pid):
    """Install engine-side hooks inside the spawned MQLLMEngine process."""
    assert mode in ("native_v0", "ours_v0"), f"invalid mode: {mode}"
    gpu_uuids = tuple(u for u in gpu_uuids_csv.split(",") if u)
    assert masked_uuids(len(gpu_uuids)) == gpu_uuids, "CUDA mask does not match assigned GPU UUIDs"
    vllm, vllm_file = _assert_vanilla_vllm(expected_vllm_root)

    import tokenizers
    import transformers
    hf_versions = {
        "transformers": str(transformers.__version__),
        "tokenizers": str(tokenizers.__version__),
    }
    hf_overlay = os.environ.get("V0_ADAPTER_HF_OVERLAY") or None
    qwen3_moe_file = os.environ.get("V0_ADAPTER_QWEN3_MOE_FILE") or None
    qwen3_moe_sha256 = None
    if hf_overlay is not None:
        ov_path = Path(hf_overlay).resolve()
        assert Path(transformers.__file__).resolve().is_relative_to(ov_path), "hf overlay did not bind transformers"
        assert Path(tokenizers.__file__).resolve().is_relative_to(ov_path), "hf overlay did not bind tokenizers"
    if qwen3_moe_file is not None:
        q_path = Path(qwen3_moe_file).resolve()
        assert q_path.is_file(), f"missing qwen3_moe file: {q_path}"
        qwen3_moe_sha256 = hashlib.sha256(q_path.read_bytes()).hexdigest()
        from vllm.model_executor.models import ModelRegistry
        cls_pair = ModelRegistry.resolve_model_cls(["Qwen3MoeForCausalLM"])
        assert cls_pair[1] == "Qwen3MoeForCausalLM", f"Qwen3MoeForCausalLM not registered: {cls_pair}"

    from vllm.engine import llm_engine
    from vllm.engine.multiprocessing import engine as mp_engine
    from vllm.engine.output_processor.stop_checker import StopChecker
    from vllm.sequence import SequenceStatus

    from ours1.chain_forecast import MIN_RECHECK_BUDGET, MIN_SURVIVORS
    from v0_scheduler import REQUEST_XARGS, SEQ_TARGET, V0ChainScheduler, V0ReplayScheduler

    # 1. Extract _ours1_xargs carried over ZMQ RPCProcessRequest before engine.add_request().
    orig_handle_process = mp_engine.MQLLMEngine._handle_process_request

    def handle_process_hook(self, request):
        xargs = getattr(request, "_ours1_xargs", None)
        if xargs:
            REQUEST_XARGS[request.request_id] = xargs
        return orig_handle_process(self, request)

    mp_engine.MQLLMEngine._handle_process_request = handle_process_hook

    if mode == "ours_v0":
        from vllm.outputs import RequestOutputFactory

        original_step = mp_engine.MQLLMEngine.engine_step

        def engine_step_hook(self):
            outputs = original_step(self)
            _send_expired_outputs(self, RequestOutputFactory)
            return outputs

        mp_engine.MQLLMEngine.engine_step = engine_step_hook

    # 2. Exact-length replay stopping hook (identical invariant to v1_replay.py).
    orig_stop = StopChecker.maybe_stop_sequence

    def stop_hook(self, seq, new_char_count, sampling_params, lora_req=None):
        target = SEQ_TARGET.get(seq.seq_id)
        if target is None:
            return orig_stop(self, seq, new_char_count, sampling_params, lora_req)
        n = seq.get_output_len()
        assert 0 < target <= sampling_params.max_tokens and n <= target
        assert seq.get_len() <= self._get_max_model_len(lora_req)
        if n == target:
            seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED

    StopChecker.maybe_stop_sequence = stop_hook

    # 3. Inject V0ReplayScheduler (native_v0) or V0ChainScheduler (ours_v0) into LLMEngine.
    orig_engine_init = llm_engine.LLMEngine.__init__

    def engine_init_hook(self, model_config, cache_config, parallel_config, scheduler_config, *args, **kwargs):
        saved_sched = llm_engine.Scheduler
        if mode == "ours_v0":
            V0ChainScheduler._init_model_config = model_config
            V0ChainScheduler._init_fit_path = fit_path
            V0ChainScheduler._init_v3 = json.loads(os.environ.get("V0_ADAPTER_V3", "{}"))
            V0ChainScheduler._init_ablation = os.environ.get("V0_ADAPTER_ABLATION", "full")
            V0ChainScheduler._init_domain_agnostic = (
                os.environ.get("V0_ADAPTER_DOMAIN_AGNOSTIC", "0").strip().lower()
                in ("1", "true", "yes")
            )
            V0ChainScheduler._init_urgency_lambda = float(
                os.environ.get("V0_ADAPTER_URGENCY_LAMBDA", "0.0")
            )
            V0ChainScheduler._init_urgency_delta_stages = float(
                os.environ.get("V0_ADAPTER_URGENCY_DELTA_STAGES", "1.0")
            )
            V0ChainScheduler._init_kv_knee_cap_ratio = float(
                os.environ.get("V0_ADAPTER_KV_KNEE_CAP_RATIO", "0.5")
            )
            llm_engine.Scheduler = V0ChainScheduler
        else:
            llm_engine.Scheduler = V0ReplayScheduler
        try:
            orig_engine_init(self, model_config, cache_config, parallel_config, scheduler_config, *args, **kwargs)
        finally:
            llm_engine.Scheduler = saved_sched

        assert "jitserve" not in sys.modules, "jitserve unexpectedly imported"
        sched = self.scheduler[0]
        engine_pid = os.getpid()
        parallel = self.parallel_config
        assert parallel.pipeline_parallel_size == 1 and parallel.tensor_parallel_size == len(gpu_uuids), (
            f"TP mismatch: parallel={parallel.tensor_parallel_size}, uuids={len(gpu_uuids)}"
        )
        if len(gpu_uuids) > 1:
            assert parallel.distributed_executor_backend == "mp", "TP>1 must use mp backend"
            assert parallel.disable_custom_all_reduce, "TP>1 on A800 must use NCCL collective path"
            assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn", "TP>1 requires spawn"
        receipt = {
            "gate": "PASS",
            "arm": mode,
            "pid": engine_pid,
            "engine_pid": engine_pid,
            "frontend_pid": int(frontend_pid),
            "multiprocess_frontend": engine_pid != int(frontend_pid),
            "gpu_uuid": gpu_uuids[0],
            "gpu_uuids": list(gpu_uuids),
            "tensor_parallel_size": int(parallel.tensor_parallel_size),
            "pipeline_parallel_size": int(parallel.pipeline_parallel_size),
            "distributed_executor_backend": parallel.distributed_executor_backend,
            "custom_all_reduce_disabled": bool(parallel.disable_custom_all_reduce),
            "worker_start_method": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"),
            "hf_versions": hf_versions,
            "hf_overlay": hf_overlay,
            "qwen3_moe_file": qwen3_moe_file,
            "qwen3_moe_sha256": qwen3_moe_sha256,
            "vllm_file": str(vllm_file),
            "vllm_version": str(getattr(vllm, "__version__", "unknown")),
            "jitserve_loaded": "jitserve" in sys.modules,
            "scheduler": type(sched).__module__ + "." + type(sched).__name__,
            "policy": self.scheduler_config.policy,
            "chunked_prefill": bool(self.scheduler_config.chunked_prefill_enabled),
            "slots": int(self.scheduler_config.max_num_seqs),
            "max_num_batched_tokens": int(self.scheduler_config.max_num_batched_tokens),
            "max_model_len": int(self.scheduler_config.max_model_len),
            "gpu_blocks": int(self.cache_config.num_gpu_blocks),
            "block_size": int(self.cache_config.block_size),
            "cpu_blocks": int(self.cache_config.num_cpu_blocks),
            "swap_bytes": int(self.cache_config.swap_space_bytes),
            "enforce_eager": bool(self.model_config.enforce_eager),
            "use_async_output_proc": bool(self.model_config.use_async_output_proc),
            "kv_capacity_tokens": int(self.cache_config.num_gpu_blocks * self.cache_config.block_size),
        }
        if mode == "ours_v0":
            receipt.update(
                ablation=sched.ablation,
                v3=sched.v3,
                v3_min_survivors=MIN_SURVIVORS,
                v3_min_recheck_budget=MIN_RECHECK_BUDGET,
                adaptive_throughput=sched.workflow_planner.forecaster.adaptive_throughput,
                recheck_throughput=sched.recheck_throughput,
                require_replacement=sched.require_replacement,
                domain_agnostic=bool(sched.domain_agnostic),
                fit_domain_agnostic=bool(sched.workflow_planner.forecaster.domain_agnostic),
                urgency_lambda=float(sched.urgency_lambda),
                urgency_delta_stages=float(sched.urgency_delta_stages),
                fit_urgency_lambda=float(sched.workflow_planner.forecaster.urgency_lambda),
                fit_urgency_delta_units=float(sched.workflow_planner.forecaster.urgency_delta_units),
                kv_bw_work_enabled=bool(sched.kv_bw_work_enabled),
                kv_knee_cap_enabled=bool(sched.kv_knee_cap_enabled),
                kv_knee_cap_ratio=float(sched.kv_knee_cap_ratio),
                kv_bw_profile=sched.kv_bw_profile,
                kv_bw_crossover=sched.kv_bw_crossover,
                fit_kv_bw_crossover=sched.workflow_planner.forecaster.kv_bw_crossover,
                kv_parity_tokens=sched.kv_parity_tokens,
                stage0_kv_cap_blocks=sched._workflow_stage0_kv_cap_blocks,
                fit_sha256=sched.fit_sha256,
                legacy_single_bos=sched.workflow_planner.forecaster.legacy_single_bos,
            )
        Path(receipt_path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    llm_engine.LLMEngine.__init__ = engine_init_hook


def run_mp_engine_hook(engine_args, usage_context, ipc_path):
    """Top-level spawn target for the backend MQLLMEngine process."""
    _install_engine_hooks(
        mode=os.environ["V0_ADAPTER_MODE"],
        receipt_path=os.environ["V0_ADAPTER_RECEIPT"],
        gpu_uuids_csv=os.environ["V0_ADAPTER_GPU_UUIDS"],
        expected_vllm_root=os.environ["V0_ADAPTER_VLLM_ROOT"],
        fit_path=os.environ["V0_ADAPTER_FIT_PATH"],
        frontend_pid=os.environ["V0_ADAPTER_FRONTEND_PID"],
    )
    from vllm.engine.multiprocessing.engine import run_mp_engine
    return run_mp_engine(engine_args, usage_context, ipc_path)


async def stream_generator_hook(
    self, request, result_generator, request_id, created_time, model_name,
    num_prompts, tokenizer, request_metadata,
):
    num_choices = 1 if request.n is None else request.n
    sent_prompt = [False] * (num_choices * num_prompts)
    num_prompt_tokens = [0] * num_prompts
    num_output_tokens = [0] * (num_choices * num_prompts)
    try:
        async for prompt_idx, res in result_generator:
            prompt_ids = res.prompt_token_ids
            if prompt_ids is not None:
                num_prompt_tokens[prompt_idx] = len(prompt_ids)
            for output in res.outputs:
                i = output.index + prompt_idx * num_choices
                delta_ids = list(output.token_ids)
                if not output.finish_reason and not output.text and not delta_ids and not num_output_tokens[i]:
                    continue
                num_output_tokens[i] += len(delta_ids)
                choice = {
                    "index": i,
                    "text": output.text,
                    "token_ids": delta_ids,
                    "finish_reason": output.finish_reason,
                    "stop_reason": output.stop_reason,
                }
                if hasattr(res, "computed_prompt_tokens"):
                    choice["computed_prompt_tokens"] = res.computed_prompt_tokens
                if not sent_prompt[i] and prompt_ids is not None:
                    choice["prompt_token_ids"] = list(prompt_ids)
                    sent_prompt[i] = True
                chunk = {
                    "id": request_id,
                    "object": "text_completion",
                    "created": created_time,
                    "model": model_name,
                    "choices": [choice],
                }
                yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"
        tot_p = sum(num_prompt_tokens)
        tot_c = sum(num_output_tokens)
        final_chunk = {
            "id": request_id,
            "object": "text_completion",
            "created": created_time,
            "model": model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": tot_p,
                "completion_tokens": tot_c,
                "total_tokens": tot_p + tot_c,
            },
        }
        yield f"data: {json.dumps(final_chunk, separators=(',', ':'))}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as exc:
        err = {"error": {"message": str(exc), "type": type(exc).__name__}}
        yield f"data: {json.dumps(err, separators=(',', ':'))}\n\n"
        yield "data: [DONE]\n\n"


def install_frontend(expected_vllm_root):
    """Install OpenAI HTTP frontend + ZMQ RPCProcessRequest xargs propagation hooks."""
    _assert_vanilla_vllm(expected_vllm_root)

    from vllm.engine.multiprocessing import client as mp_client
    from vllm.entrypoints.openai import api_server, protocol, serving_completion

    # 1. Allow vllm_xargs / return_token_ids on OpenAI CompletionRequest without disk edits.
    protocol.CompletionRequest.model_config["extra"] = "allow"
    protocol.CompletionRequest.model_rebuild(force=True)

    # 2. Capture vllm_xargs in create_completion -> MQLLMEngineClient.generate -> RPCProcessRequest.
    orig_create = serving_completion.OpenAIServingCompletion.create_completion

    async def create_completion_hook(self, request, raw_request):
        extra = getattr(request, "model_extra", None) or {}
        xargs = extra.get("vllm_xargs")
        token = CURRENT_XARGS.set(dict(xargs) if isinstance(xargs, dict) else None)
        try:
            return await orig_create(self, request, raw_request)
        finally:
            CURRENT_XARGS.reset(token)

    serving_completion.OpenAIServingCompletion.create_completion = create_completion_hook

    orig_mp_generate = mp_client.MQLLMEngineClient.generate

    def mp_generate_hook(self, *args, **kwargs):
        xargs = CURRENT_XARGS.get()
        if xargs:
            rid = kwargs.get("request_id")
            if rid is None and len(args) > 2:
                rid = args[2]
            if rid is not None:
                PENDING_FRONTEND_XARGS[rid] = xargs
        return orig_mp_generate(self, *args, **kwargs)

    mp_client.MQLLMEngineClient.generate = mp_generate_hook

    orig_rpc_cls = mp_client.RPCProcessRequest

    def rpc_process_request_factory(*args, **kwargs):
        req = orig_rpc_cls(*args, **kwargs)
        xargs = PENDING_FRONTEND_XARGS.pop(req.request_id, None)
        if xargs:
            req._ours1_xargs = xargs
        return req

    mp_client.RPCProcessRequest = rpc_process_request_factory

    # 3. Emit exact prompt_token_ids + delta token_ids + usage in SSE stream for replay_http.py.
    serving_completion.OpenAIServingCompletion.completion_stream_generator = stream_generator_hook

    # 4. Route spawned MQLLMEngine process through a cleanly importable module target.
    import v0_entry as _self_mod
    api_server.run_mp_engine = _self_mod.run_mp_engine_hook


def main():
    mode = sys.argv[1]
    receipt_path = sys.argv[2]
    gpu_uuids_csv = sys.argv[3]
    expected_vllm_root = sys.argv[4]
    fit_path = sys.argv[5]
    serve_argv = sys.argv[6:]

    os.environ["V0_ADAPTER_MODE"] = mode
    os.environ["V0_ADAPTER_RECEIPT"] = receipt_path
    os.environ["V0_ADAPTER_GPU_UUIDS"] = gpu_uuids_csv
    os.environ["V0_ADAPTER_VLLM_ROOT"] = expected_vllm_root
    os.environ["V0_ADAPTER_FIT_PATH"] = fit_path
    os.environ["V0_ADAPTER_FRONTEND_PID"] = str(os.getpid())

    install_frontend(expected_vllm_root)

    from vllm.entrypoints.openai import api_server
    from vllm.entrypoints.openai.cli_args import make_arg_parser
    from vllm.utils import FlexibleArgumentParser
    import uvloop

    parser = FlexibleArgumentParser(description="Vanilla vLLM V0 OpenAI-Compatible Server")
    parser = make_arg_parser(parser)
    args = parser.parse_args(serve_argv)
    uvloop.run(api_server.run_server(args))


if __name__ == "__main__":
    main()
