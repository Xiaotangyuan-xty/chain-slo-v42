"""Exact-length replay adapter for the published JITServe Sarathi-style arm."""

import os
from pathlib import Path
import sys

from anew_official_entry import install, run_upstream_cli
from replay_http import need


ARTIFACT_COMMIT = "ef3ab0c3f3cf42baa6dc3f928bee7675c2efa0c6"
METHOD = "sarathi-style-jitserve-artifact"
SCHEDULER = "vllm.core.scheduler.Scheduler"
RECIPE = "scripts/e2e/benchmark_rps.sh:fcfs"
RECIPE_ARGS = (
    "--scheduling-policy", "fcfs", "--enable-chunked-prefill", "True",
    "--max-num-seqs", "128", "--penalty-factor", "100", "--gmax-window", "32",
)


def engine_receipt(server, args, engine, *, uuids, jitserve=False):
    sched, cache, parallel = engine.scheduler_config, engine.cache_config, engine.parallel_config
    types = [type(s).__module__ + "." + type(s).__name__ for s in engine.scheduler]
    policy = "jitserve" if jitserve else "fcfs"
    scheduler_name = "jitserve.scheduler.slo_scheduler.SLOScheduler" if jitserve else SCHEDULER
    need(types == [scheduler_name] and sched.policy == policy, f"not the artifact's {policy.upper()} scheduler")
    expected_chunked = jitserve or os.environ.get("SARATHI_ARTIFACT_BASELINE_MODE", "sarathi") == "sarathi"
    need(sched.chunked_prefill_enabled is expected_chunked,
         "artifact chunked prefill does not match the selected baseline")
    expected_context = int(os.environ.get("SARATHI_ARTIFACT_MAX_MODEL_LEN", "8192"))
    need(sched.max_num_seqs == 128 and sched.max_model_len == expected_context
         and args.gmax_window == 32 and args.penalty_factor == 100,
         "artifact serving limits changed")
    need(args.swap_space == 8 and cache.swap_space_bytes == 8 * 1024 ** 3
         and args.num_gpu_blocks_override is None and not args.disable_async_output_proc,
         "artifact cache or execution settings changed")
    expected_batch_tokens = (
        sched.max_model_len
        if not expected_chunked
        else 512
    )
    need(sched.max_num_batched_tokens == expected_batch_tokens,
         "artifact batch token limit changed")
    need(cache.num_gpu_blocks > 0 and cache.block_size > 0, "no profiled GPU KV capacity")
    need(parallel.pipeline_parallel_size == 1 and len(uuids) == parallel.tensor_parallel_size,
         "engine parallelism does not match the assigned GPUs")
    need(len(uuids) == 1 or parallel.distributed_executor_backend == "mp",
         "multi-GPU replay must use local multiprocessing")
    need(len(uuids) == 1 or parallel.disable_custom_all_reduce,
         "multi-GPU A800 replay must use the NCCL collective path")
    flags = (server.use_prediction, server.use_graph_matching, server.use_online_refinement)
    if jitserve:
        need(all(flags) and type(server.prediction_client).__module__ == "jitserve.request_analyzer.prediction"
             and bool(server.deepresearch_base_graphs), "official JITServe prediction or graphs not active")
    else:
        need(not any(flags) and server.prediction_client is None, "a JITServe SLO mechanism was active")
    arm = "jitserve-native" if jitserve else (
        "sarathi-style-jitserve-artifact"
        if os.environ.get("SARATHI_ARTIFACT_BASELINE_MODE", "sarathi") == "sarathi"
        else "vllm-fcfs-artifact"
    )
    return dict(
        gate="PASS", arm=arm,
        recipe="scripts/e2e/benchmark_rps.sh:jitserve" if jitserve else RECIPE,
        artifact_commit=ARTIFACT_COMMIT,
        pid=os.getpid(), gpu_uuid=uuids[0], gpu_uuids=list(uuids), scheduler=types[0],
        policy=sched.policy, chunked_prefill=sched.chunked_prefill_enabled,
        prediction=flags[0], graph_matching=flags[1], online_refinement=flags[2],
        custom_all_reduce_disabled=parallel.disable_custom_all_reduce,
        tensor_parallel_size=parallel.tensor_parallel_size,
        pipeline_parallel_size=parallel.pipeline_parallel_size,
        slots=sched.max_num_seqs, block_size=cache.block_size,
        gpu_blocks=cache.num_gpu_blocks, cpu_blocks=cache.num_cpu_blocks,
        swap_bytes=cache.swap_space_bytes, max_model_len=sched.max_model_len,
        max_num_batched_tokens=sched.max_num_batched_tokens,
        baseline_mode=None if jitserve else os.environ.get("SARATHI_ARTIFACT_BASELINE_MODE", "sarathi"),
        official_training_graphs=len(server.deepresearch_base_graphs) if jitserve else 0,
        enforce_eager=engine.model_config.enforce_eager, observer="output-only",
    )


def main():
    repo, receipt = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    uuids = tuple(sys.argv[3].split(","))
    import tokenizers
    import transformers

    versions = dict(transformers=transformers.__version__, tokenizers=tokenizers.__version__)
    overlay = os.environ.get("SARATHI_ARTIFACT_HF_OVERLAY")
    jitserve = os.environ.get("SARATHI_ARTIFACT_JITSERVE_TP2") == "1"
    if overlay is not None:
        path = Path(overlay).resolve()
        need(versions == dict(transformers="4.51.3", tokenizers="0.21.4")
             and all(Path(module.__file__).resolve().is_relative_to(path)
                     for module in (transformers, tokenizers)),
             "Qwen3 Hugging Face compatibility overlay did not bind")

    def observe(server, args, engine):
        if len(uuids) > 1:
            need(os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == "spawn",
                 "TP replay requires fresh CUDA worker processes")
        return dict(engine_receipt(server, args, engine, uuids=uuids, jitserve=jitserve),
                    hf_versions=versions, hf_overlay=overlay,
                    worker_start_method=os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"))

    server = install(repo, receipt, uuids[0], gpu_uuids=uuids,
                     receipt_builder=observe)
    run_upstream_cli(repo, server, sys.argv[4:])


if __name__ == "__main__":
    main()
