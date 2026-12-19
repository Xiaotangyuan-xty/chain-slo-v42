"""Run JITServe's own CLI, adding only exact-output replay and wire receipts."""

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

# These entry points are launched as standalone scripts from the artifact venv.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from native_replay import NativeReplay


def masked_uuids():
    cuda = ctypes.CDLL("libcuda.so.1")
    visible = ctypes.c_int()
    assert cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(visible)) == 0
    devices = []
    for index in range(visible.value):
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte * 16)()
        assert cuda.cuDeviceGet(ctypes.byref(device), index) == 0
        assert cuda.cuDeviceGetUuid(ctypes.byref(raw), device) == 0
        devices.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return tuple(devices)


def masked_uuid():
    device, = masked_uuids()
    return device


def install(repo, receipt_path, gpu_uuid, *, gpu_uuids=None, receipt_builder=None):
    if gpu_uuids is None:
        assert masked_uuid() == gpu_uuid, "legacy CUDA mask did not resolve to the assigned GPU"
    elif masked_uuids() != tuple(gpu_uuids):
        raise ValueError("legacy CUDA mask does not match the ordered Slurm allocation")
    from jitserve import server
    from jitserve.scheduler.policy import SLOPolicy
    from jitserve.scheduler.slo_scheduler import SLOScheduler
    from vllm.engine.output_processor.stop_checker import StopChecker

    for module, name in ((server, "jitserve/server.py"), (SLOPolicy, "jitserve/scheduler/policy.py"),
                         (SLOScheduler, "jitserve/scheduler/slo_scheduler.py"),
                         (StopChecker, "third_party/vllm/vllm/engine/output_processor/stop_checker.py")):
        assert Path(inspect.getfile(module)).resolve() == repo / name, f"unofficial import: {name}"

    # The pinned JITServe server hard-codes max_model_len=8192 immediately
    # after parsing the CLI arguments. Keep the base untouched, and apply the
    # model-specific context contract at the adapter boundary instead.
    original_create = server.AsyncLLMEngine.from_engine_args

    def create(engine_args, *args, **kwargs):
        context = os.environ.get("SARATHI_ARTIFACT_MAX_MODEL_LEN")
        if context is not None:
            engine_args.max_model_len = int(context)
        return original_create(engine_args, *args, **kwargs)

    server.AsyncLLMEngine.from_engine_args = staticmethod(create)
    replay = NativeReplay(server, StopChecker)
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
                first_frame = prompt_receipt is None
                if first_frame:
                    raw = json.dumps(output.prompt_token_ids, separators=(",", ":")).encode()
                    prompt_receipt = (len(output.prompt_token_ids), hashlib.sha256(raw).hexdigest())
                receipt = {
                    "prompt_tokens": prompt_receipt[0], "prompt_sha256": prompt_receipt[1],
                    "output_tokens": len(item.token_ids), "reason": item.finish_reason,
                }
                if first_frame:
                    target, cap = replay.targets[request_info]
                    receipt.update(native_target=target, native_cap=cap)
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
        contract = replay.bind(engine)
        if receipt_builder is not None:
            receipt = receipt_builder(server, args, engine)
            receipt.update(contract)
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
            return app
        cache, sched = engine.cache_config, engine.scheduler_config
        scheduler_types = [type(s).__module__ + "." + type(s).__name__ for s in engine.scheduler]
        assert scheduler_types == ["jitserve.scheduler.slo_scheduler.SLOScheduler"]
        assert args.swap_space == 8 and cache.swap_space_bytes == 8 * 1024 ** 3
        assert sched.max_num_seqs == 128 and args.gmax_window == 32 and args.penalty_factor == 100
        assert args.num_gpu_blocks_override is None and not args.disable_async_output_proc
        assert server.use_prediction and server.use_graph_matching and server.use_online_refinement
        assert type(server.prediction_client).__module__ == "jitserve.request_analyzer.prediction"
        assert len(server.deepresearch_base_graphs) > 0, "official training graphs were not loaded"
        receipt_path.write_text(json.dumps({
            **contract,
            "gate": "PASS", "gpu_uuid": gpu_uuid, "pid": os.getpid(),
            "scheduler": scheduler_types[0], "predictor": type(server.prediction_client).__module__,
            "swap_bytes": cache.swap_space_bytes, "gpu_blocks": cache.num_gpu_blocks,
            "block_size": cache.block_size,
            "cpu_blocks": cache.num_cpu_blocks, "slots": sched.max_num_seqs,
            "max_num_batched_tokens": sched.max_num_batched_tokens,
            "max_model_len": sched.max_model_len, "enforce_eager": engine.model_config.enforce_eager,
            "official_training_graphs": len(server.deepresearch_base_graphs),
            "top_k_selection": args.top_k_selection, "gmax_window": args.gmax_window,
            "penalty_factor": args.penalty_factor, "observer": "output-only",
        }, indent=2) + "\n")
        return app

    server.init_app = init
    return server


def run_upstream_cli(repo, server, argv):
    source = repo / "jitserve/server.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    tail = tree.body[-1]
    assert isinstance(tail, ast.If) and ast.unparse(tail.test) == "__name__ == '__main__'"
    # Execute the upstream CLI parser and run_server call with the observation
    # hooks already installed. Do not duplicate or shadow its defaults.
    sys.argv = [str(source), *argv]
    exec(compile(ast.Module(body=tail.body, type_ignores=[]), str(source), "exec"), server.__dict__)


def main():
    repo, receipt, gpu_uuid = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
    server = install(repo, receipt, gpu_uuid)
    run_upstream_cli(repo, server, sys.argv[4:])


if __name__ == "__main__":
    main()
