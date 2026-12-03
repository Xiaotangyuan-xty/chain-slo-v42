# Ours1 on upstream vLLM 0.34.0

This port starts from `2e473ed` and leaves the JITServe experiment
unchanged. The V1 scheduler subclass lives in
[`programs/ours1/v1_scheduler.py`](../../programs/ours1/v1_scheduler.py) and does
not patch the installed wheel. It reuses the frozen FIT bank, D1 ranking and
D2 checks for complete waiting cohorts. Replanning follows queue/membership
changes and deadline crossings. Admitted stages reserve their successor slots
for at most 120 ms and fast-track complete successor cohorts. Slot releases
can promote already-scored standby candidates without a full FIT pass. One
logical admission may span several native chunks/steps; Cohort is not a
promise of same-step execution.

There is no CPU Swap shim. By default V1 decides what to preempt. The
experimental `OURS1_V1_PREEMPTION=1` option permits a guarded replacement on
a full batch when a complete arriving cohort fits and its predicted density,
after the victims' re-prefill work, beats their incumbent scores. It uses
native V1 recompute and does not re-admit the victim in the same step. It is
independent of the fast-track and standby changes.

## CPU checks

```sh
PYTHONPATH=programs python -B -m unittest discover -s harness/vllm_v1 -v
# To also exercise the installed 0.34.0 scheduler with synthetic worker output:
CUDA_VISIBLE_DEVICES= VLLM_PLUGINS= PYTHONPATH=programs \
  OURS1_V1_TEST_MODEL=/path/to/local/llama-config \
  python -B -m unittest discover -s harness/vllm_v1 -v
```

The native checks read the model config but do not load weights or start a GPU
worker. On `gpu-node1` the `uv` executable is `/home/taig/.local/bin/uv`; the
existing `/home/taig/.cache/uv` contains vLLM 0.34.0. Use a separate venv for
GPU work; do not modify an unrelated run or the existing legacy environment.

## Single-GPU smoke, after choosing an idle GPU

Use a vLLM 0.34.0 environment, from the repository root. This early integration
supports synchronous FCFS, text-only requests, one engine/GPU, and a single KV
cache group, with no prefix caching, speculation, transfers or LoRA.

```sh
PYTHONPATH="$PWD/programs" vllm serve /path/to/Meta-Llama-3.1-8B-Instruct \
  --served-model-name ours1-smoke --host 127.0.0.1 --port 8000 \
  --scheduler-cls ours1.v1_scheduler.ChainScheduler \
  --no-async-scheduling --no-enable-prefix-caching --enforce-eager \
  --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 2048
python harness/vllm_v1/smoke_http.py --model ours1-smoke
```

For a stock V1 smoke, use the same command without `--scheduler-cls` and retain
identical resource/engine settings. Use different ports or serial launches.

Workflow members carry metadata through `SamplingParams.extra_args["ours1"]`,
or through OpenAI `vllm_xargs.ours1` as a JSON **string**. Required fields are
`chain_id` (unique per workflow run), `domain`, `stage_widths` (declared
topology), `stage` and `member` (zero-based), and `deadline_unix_s` (the same
absolute deadline for all members). Optional `generation_caps` declares a cap
per stage and must match the current request's `max_tokens`. Submit siblings
concurrently and wait for all siblings before submitting the next stage. If a
chain expires or fails, its existing requests can run as best effort; the
caller remains responsible for canceling outstanding requests at cutoff.
Malformed metadata is logged and treated as ordinary native traffic rather
than crashing the engine. `OURS1_FIT_PATH` overrides the repo's default FIT bank.

## Audited frozen replay

For the existing frozen dataset, use `launch_pair.py`. Its native arm uses
`ours1.v1_replay.ReplayScheduler` (stock scheduling plus the same output
stopper as Ours1). The stopper strips the private target before admitting
the request and never changes the model-runner sampling cap. Only when
handling emitted tokens does it give V1 the exact output length. The client
opens a fresh HTTP connection for each member (no retries across a cutoff),
counts streamed token IDs, validates server usage, and verifies matching
prompt-token hashes across the two arms. It grades a chain only if it finishes
within both its deadline and the no-drain window. Deadline budgets use
`per-stage SLO × depth` from the dataset and are anchored to planned arrivals.

```sh
python harness/vllm_v1/launch_pair.py \
  --gpu 2 --gpu-uuid <authorized-gpu-uuid> \
  --study <frozen-study-root> --workload <case-WORKLOAD.json> \
  --model <local-model> --out <new-run-directory> --window 180 --slots 8 --smoke
```

Remove `--smoke` to keep the exact arrival offsets and run a timed window
over the original trace. Use `--kv-cache-bytes` to hold native KV memory
fixed and `--reverse` to reverse pair order. `--preemption` enables only
the optional Ours1 recompute policy. Engine-level audit logging is enabled
for the short smoke, not for timed runs.

GPU2 verification: the ten-topology frozen smoke completed all 59 requests
in each arm with identical prompt-token receipts and exactly the frozen
lengths. The handoff-enabled smoke recorded 35 fast-track requests,
3 standby refills and 25 plans reserving handoff slots. These are
correctness and mechanism checks, not a timed performance result.
The two-slot recompute probe witnessed one replacement while preserving the
32-token replacement and both 512-token victim targets.

On the same GPU, a 300 s prefix of the mixed-depth 0.6 trace run with
fast-track and standby, **without** proactive preemption, matched 650
completed prompt receipts at the same 134,144-token KV capacity. Native/Ours1
were 3426.40/4017.61 credit/s and completed 78/94 of 157 roots on time.
This prefix is a pilot, not an estimate of the full 1800 s workload.
