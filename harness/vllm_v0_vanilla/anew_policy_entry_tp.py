"""Run JITServe artifact policies (ours / autellix / ltr) on TP=1/2/4 (with optional Qwen3 HF overlay)."""

import ast
from contextvars import ContextVar
import ctypes
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import uuid


EXPECTED_POLICY_CLS = {
    "ltr": "SJFPolicy",
    "autellix": "LASPolicy",
    "jitserve": "SLOPolicy",
    "ours": "FCFSPolicy",
}


def masked_uuids(expected_count):
    cuda = ctypes.CDLL("libcuda.so.1")
    visible = ctypes.c_int()
    assert cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(visible)) == 0
    assert visible.value == expected_count, (
        f"expected {expected_count} GPUs, got {visible.value}"
    )
    out = []
    for idx in range(expected_count):
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte * 16)()
        assert cuda.cuDeviceGet(ctypes.byref(device), idx) == 0
        assert cuda.cuDeviceGetUuid(ctypes.byref(raw), device) == 0
        out.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return tuple(out)


def install(repo, receipt_path, gpu_uuids_csv, policy_name):
    assert policy_name in EXPECTED_POLICY_CLS, f"unsupported policy: {policy_name}"
    gpu_uuids = tuple(u for u in gpu_uuids_csv.split(",") if u)
    assert masked_uuids(len(gpu_uuids)) == gpu_uuids, "CUDA mask did not resolve to assigned GPU UUIDs"

    import tokenizers
    import transformers
    hf_versions = {
        "transformers": str(transformers.__version__),
        "tokenizers": str(tokenizers.__version__),
    }
    hf_overlay = os.environ.get("ANEW_POLICY_HF_OVERLAY") or None
    if hf_overlay is not None:
        ov_path = Path(hf_overlay).resolve()
        assert Path(transformers.__file__).resolve().is_relative_to(ov_path), "hf overlay did not bind transformers"
        assert Path(tokenizers.__file__).resolve().is_relative_to(ov_path), "hf overlay did not bind tokenizers"

    from jitserve import server
    from jitserve.scheduler.policy import BasePolicy
    from jitserve.scheduler.slo_scheduler import SLOScheduler
    from vllm.engine.output_processor.stop_checker import StopChecker
    from vllm.sequence import SequenceStatus

    for module, name in (
        (server, "jitserve/server.py"),
        (BasePolicy, "jitserve/scheduler/policy.py"),
        (SLOScheduler, "jitserve/scheduler/slo_scheduler.py"),
        (StopChecker, "third_party/vllm/vllm/engine/output_processor/stop_checker.py"),
    ):
        assert Path(inspect.getfile(module)).resolve() == repo / name, f"unofficial import: {name}"

    original_stop = StopChecker.maybe_stop_sequence

    def stop(self, seq, new_char_count, sampling_params, lora_req=None):
        target = sampling_params.target_output_length
        if target is None:
            return original_stop(self, seq, new_char_count, sampling_params, lora_req)
        n = seq.get_output_len()
        assert 0 < target <= sampling_params.max_tokens and n <= target
        assert seq.get_len() <= self._get_max_model_len(lora_req)
        if n == target:
            seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED

    if policy_name == "ours":
        from ours_jitserve import install_ours
        install_ours(server, repo)
    else:
        StopChecker.maybe_stop_sequence = stop
        if policy_name in ("jitserve", "ltr", "autellix"):
            # JITServe's pinned server overwrites the parsed context length
            # with 8192. Restore the launcher's model-specific context without
            # modifying the JITServe base.
            original_create = server.AsyncLLMEngine.from_engine_args

            def create(engine_args, *args, **kwargs):
                context = os.environ.get("SARATHI_ARTIFACT_MAX_MODEL_LEN")
                if context is not None:
                    engine_args.max_model_len = int(context)
                return original_create(engine_args, *args, **kwargs)

            server.AsyncLLMEngine.from_engine_args = staticmethod(create)
    original_refine = server._refine_online
    current = ContextVar("official_replay_output_receipt", default=None)

    async def observe(generator, request_info, prompt):
        prompt_receipt = None
        try:
            async for output in original_refine(generator, request_info, prompt):
                if not output.outputs:
                    current.set(None)
                    yield output
                    continue
                item, = output.outputs
                if prompt_receipt is None:
                    raw = json.dumps(output.prompt_token_ids, separators=(",", ":")).encode()
                    prompt_receipt = (len(output.prompt_token_ids), hashlib.sha256(raw).hexdigest())
                receipt = {
                    "prompt_tokens": prompt_receipt[0],
                    "prompt_sha256": prompt_receipt[1],
                    "output_tokens": len(item.token_ids),
                    "reason": item.finish_reason,
                }
                if policy_name == "ours" and hasattr(output, "computed_prompt_tokens"):
                    receipt.update(policy_outcome=item.stop_reason,
                                   computed_prompt_tokens=output.computed_prompt_tokens)
                current.set(receipt)
                yield output
        finally:
            current.set(None)

    class ResponseJSON:
        def dumps(self, data, *args, **kwargs):
            observed = current.get()
            if observed is not None and isinstance(data, dict) and {"text", "tbt", "service_gain"} <= data.keys():
                data = dict(data, replay_receipt=observed)
            return json.dumps(data, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(json, name)

    server._refine_online = observe
    server.json = ResponseJSON()
    original_init = server.init_app

    async def init(args, *a, **kw):
        app = await original_init(args, *a, **kw)
        engine = server.engine.engine
        cache, sched_cfg, parallel = engine.cache_config, engine.scheduler_config, engine.parallel_config
        sched_obj = engine.scheduler[0]
        sched_cls = type(sched_obj).__module__ + "." + type(sched_obj).__name__
        expected_sched = (
            "jitserve.scheduler.slo_scheduler.SLOScheduler"
            if policy_name == "jitserve"
            else "vllm.core.scheduler.Scheduler"
        )
        extra = {}
        if policy_name == "ours":
            from ours_jitserve import verify_ours
            expected_sched = "ours_jitserve.ArtifactChainScheduler"
            extra = verify_ours(server, sched_obj, StopChecker, original_stop)
        elif policy_name == "jitserve":
            assert server.use_prediction and server.use_graph_matching and server.use_online_refinement
            assert type(server.prediction_client).__module__ == "jitserve.request_analyzer.prediction"
            assert server.deepresearch_base_graphs
            extra = dict(official_training_graphs=len(server.deepresearch_base_graphs),
                         predictor=type(server.prediction_client).__module__)
        assert sched_cls == expected_sched, f"unexpected scheduler {sched_cls} (expected {expected_sched})"
        policy_obj = getattr(sched_obj, "policy", None)
        policy_cls = type(policy_obj).__name__ if policy_obj is not None else "None"
        assert policy_cls == EXPECTED_POLICY_CLS[policy_name], (
            f"expected policy {EXPECTED_POLICY_CLS[policy_name]}, got {policy_cls}"
        )
        assert parallel.pipeline_parallel_size == 1 and parallel.tensor_parallel_size == len(gpu_uuids)
        if len(gpu_uuids) > 1:
            assert parallel.distributed_executor_backend == "mp"
            assert parallel.disable_custom_all_reduce
            assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn"
        assert args.swap_space == 8 and cache.swap_space_bytes == 8 * 1024 ** 3
        assert sched_cfg.max_num_seqs == 128
        assert args.num_gpu_blocks_override is None and not args.disable_async_output_proc
        if policy_name == "ltr":
            assert server.use_prediction and not server.use_online_refinement and not server.use_graph_matching
            assert type(server.prediction_client).__module__ == "jitserve.request_analyzer.prediction"
        elif policy_name == "autellix":
            assert not server.use_prediction and not server.use_graph_matching

        receipt_path.write_text(json.dumps({
            "gate": "PASS",
            "arm": policy_name,
            **extra,
            "gpu_uuid": gpu_uuids[0],
            "gpu_uuids": list(gpu_uuids),
            "tensor_parallel_size": int(parallel.tensor_parallel_size),
            "pipeline_parallel_size": int(parallel.pipeline_parallel_size),
            "custom_all_reduce_disabled": bool(parallel.disable_custom_all_reduce),
            "worker_start_method": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"),
            "hf_versions": hf_versions,
            "hf_overlay": hf_overlay,
            "pid": os.getpid(),
            "scheduler": sched_cls,
            "policy_class": policy_cls,
            "scheduling_policy": sched_cfg.policy,
            "use_prediction": bool(server.use_prediction),
            "use_graph_matching": bool(server.use_graph_matching),
            "use_online_refinement": bool(server.use_online_refinement),
            "chunked_prefill": bool(sched_cfg.chunked_prefill_enabled),
            "swap_bytes": cache.swap_space_bytes,
            "gpu_blocks": cache.num_gpu_blocks,
            "block_size": cache.block_size,
            "kv_capacity_tokens": cache.num_gpu_blocks * cache.block_size,
            "cpu_blocks": cache.num_cpu_blocks,
            "slots": sched_cfg.max_num_seqs,
            "max_num_batched_tokens": sched_cfg.max_num_batched_tokens,
            "max_model_len": sched_cfg.max_model_len,
            "enforce_eager": engine.model_config.enforce_eager,
            "use_async_output_proc": engine.model_config.use_async_output_proc,
            "observer": "output-only",
        }, indent=2) + "\n")
        return app

    server.init_app = init
    return server


def main():
    repo = Path(sys.argv[1]).resolve()
    receipt = Path(sys.argv[2])
    gpu_uuids_csv = sys.argv[3]
    policy_name = sys.argv[4]
    server = install(repo, receipt, gpu_uuids_csv, policy_name)
    source = repo / "jitserve/server.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    tail = tree.body[-1]
    assert isinstance(tail, ast.If) and ast.unparse(tail.test) == "__name__ == '__main__'"
    sys.argv = [str(source), *sys.argv[5:]]
    exec(compile(ast.Module(body=tail.body, type_ignores=[]), str(source), "exec"), server.__dict__)


if __name__ == "__main__":
    main()
