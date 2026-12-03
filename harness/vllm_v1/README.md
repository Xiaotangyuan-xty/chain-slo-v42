# Ours1 on upstream vLLM 0.34.0

This first port starts from `2e473ed` and leaves the JITServe experiment
unchanged. The V1 scheduler subclass lives in
[`programs/ours1/v1_scheduler.py`](../../programs/ours1/v1_scheduler.py) and does
not patch the installed wheel. It reuses the frozen FIT bank, D1 ranking and
D2 checks for complete waiting cohorts. Replanning follows queue/membership
changes and deadline crossings. Waiting members of a partially scheduled
cohort are prioritized over fresh cohorts. One logical admission may span
several native chunks/steps; Cohort is not a promise of same-step execution.

The first port does **not** proactively evict running requests, reimplement
CPU Swap, or port the 120 ms handoff reservation and cached standby refill.
The continuation ranking boost is used for eligible waiting stages; it does
not guarantee the old fast-track transition under a full batch. Native vLLM
decides what to execute, preempt and recompute. A full batch therefore cannot
be displaced by a newly arrived high-credit workflow through Ours1 in this
port. No frozen generation target is sent by the smoke test.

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

## GPU smoke checks

Set `OURS1_V1_SMOKE_AUDIT` to a fresh local file path when launching the custom
arm to collect bind, plan, first-dispatch and finish records. Leave it unset
for timing runs. The HTTP smoke accepts `--widths` and `--stagger-ms` to
exercise cohorts with siblings arriving in different API calls.

On a single A40, upstream vLLM and this port each completed 18 requests across
`[1,3,1]`, `[2,2,1,1]`, and `[1,2,1,1,1,1]` with a four-request native
capacity. The port bound and dispatched all 18 requests; every member's
first dispatch followed registration of its entire cohort. The trace recorded
13 FIT estimates over 20 plans, including 11 plans holding waiting requests.
These are wire and lifecycle checks, not a frozen-replay performance result.
