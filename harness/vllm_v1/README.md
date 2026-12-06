# Ours1 on upstream vLLM 0.34.0

This port starts from `2e473ed` and leaves the JITServe experiment
unchanged. The V1 scheduler subclass lives in
[`programs/ours1/v1_scheduler.py`](../../programs/ours1/v1_scheduler.py) and does
not patch the installed wheel. It reuses the frozen FIT bank, D1 ranking and
D2 checks for complete waiting cohorts. Replanning follows queue/membership
changes and deadline crossings. Admitted stages reserve their successor slots
for at most 120 ms, but complete successors can still use fast-track after
the reservation expires. A successor can spend its own reserved slots,
not another chain's. Fast-track and partially dispatched cohorts check
current FIT feasibility before admitting additional requests. A known
zero-probability cohort cannot use this priority to bypass admission;
unknown FIT coverage is not treated as a zero. With optional banking
enabled, a viable two- or
three-member cohort that waited at least 1 s can bank up to two free
slots for up to 2 s, with a 2 s cooldown
from the actual dispatch, cancellation, or expiry of the reservation.
It must still fit the short-horizon KV budget. A reservation does not
block a different cohort's beneficial replacement if that move preserves
the banked slots. The FIT cooldown retries deferred eligible work,
not unchanged steps with no slots to score. Slot releases
can promote already-scored standby candidates without a full FIT pass. One
logical admission may span several native chunks/steps; Cohort is not a
promise of same-step execution.

There is no CPU Swap shim. By default V1 decides what to preempt. The
`OURS1_V1_PREEMPTION=1` option is the full-policy configuration used for
the paired validation below. It permits a guarded replacement under slot
or KV pressure. After the live victims' re-prefill work, the incoming
cohort's density must beat both the running victims' priorities and
the priorities of any planned admissions it displaces. Planned admissions
that still fit remain visible. An expired or failed stage can release
individual running members without losing a viable cohort. Native
V1 recompute preserves emitted tokens and the victim stays out of the
replacement step. Only reclaimable allocator blocks count as physical
release; cancelled growth is tracked separately from physical capacity.
The replacement, retained admissions, and survivor growth must fit
both the native preflight and the actual post-preempt block pool.
This is not a port of the legacy CPU swap budget or
the legacy full working-set reselection at every replan.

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
chain expires or fails, its existing requests can run as best effort
in drain mode. The policy is not a guarantee of zero late completions:
forecasts can be wrong and a running request is not canceled solely
because its deadline passes. The caller remains responsible for
canceling outstanding requests at cutoff.
Malformed metadata is logged and treated as ordinary native traffic rather
than crashing the engine. `OURS1_FIT_PATH` overrides the repo's default FIT bank.

## Audited frozen replay

For the existing frozen dataset, use `launch_pair.py`. Its native arm uses
`ours1.v1_replay.ReplayScheduler` (stock scheduling plus the same output
stopper as Ours1). The launcher pins the repository's frozen FIT bank so
a shell-level `OURS1_FIT_PATH` cannot silently change the paired experiment.
Each arm gets a private short directory under `/tmp` for vLLM IPC;
long output paths do not extend Unix socket paths.
The stopper strips the private target before admitting
the request and never changes the model-runner sampling cap. Only when
handling emitted tokens does it give V1 the exact output length. The client
opens a fresh HTTP connection for each member (no retries across a cutoff),
counts streamed token IDs, validates server usage, and verifies matching
prompt-token hashes across the two arms. Offline comparison also checks
the frozen inputs for requests attempted by both arms (including censored
requests), verifies stage barriers and recomputes the metrics. It grades
a chain only if it finishes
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
the optional Ours1 recompute policy. For a timed policy-to-policy pair,
pass `--reference-programs /path/to/reference/programs` together with
`--kv-cache-bytes`. The two arms share the replay client, FIT and engine
settings; the launcher verifies that only the V1 scheduler and policy
source files can differ and records both hashes. This mode applies
`--preemption` equally to both arms. Engine-level audit logging is enabled
for the short smoke, not for timed runs.

For a single-arm rate sweep, run each case with `--single-arm`,
`--kv-cache-bytes` and the intended `--window`. Add
`--reference-programs /path/to/frozen/programs` to load the exact
historical scheduler without running a second arm. `SINGLE.json`
records the audited scores, source hashes, observed KV capacity, and
slot steps. A single arm does not establish a gain over a comparator.

Wide banking is off by default. Pass `--wide-bank` to the launcher,
or set `OURS1_V1_WIDE_BANK=1` when serving directly, to opt in.
Use `--wide-bank-ablation` with fixed `--kv-cache-bytes` instead of
`--reference-programs` to run the identical current policy with bank
off (`wide_off`) versus on (`ours1`). Outside the launcher,
`OURS1_V1_WIDE_BANK=0` disables it. The pair records reserved and
empty slot-steps over model-executing steps inside the window; a held
empty slot does not by itself prove a different request could run.
The cooldown is global and banking can trade narrow-chain latency
and aggregate credit for more timely wide admissions.

For wide-root diagnostics, run:

```sh
python harness/vllm_v1/first_stage.py /path/to/reference/http /path/to/ours1/http
```

This reports both `[3,1]` and `[3,2,1,1]`, plus width-one roots when
present to measure collateral waiting. First-stage wait is measured
from planned arrival until the last sibling emits its first token,
including prefill. The conditional median excludes censored roots;
the restricted mean includes them and caps each wait at the earlier
of the workflow deadline and the measurement cutoff.

The comparator is native vLLM V1 FCFS with the shared exact-length
hook, **not Anew or the JITServe baseline**. Both arms run synchronous
eager execution on the same card, so the pair measures this scheduler
under that execution mode, not the fastest upstream configuration.
The exact replay reproduces the frozen prompts and token *counts*,
not the reference text generated in the JITServe run. The no-drain
credit formula matches JITServe (prompt tokens + 8 × output tokens
for timely chains), but V1 grades deadlines from the planned arrival
instead of the client's actual dispatch timestamp.

GPU2 verification: the ten-topology frozen smoke completed all 59 requests
in each arm with identical prompt-token receipts and exactly the frozen
lengths. In the handoff-enabled smoke, 35 requests were named in fast-track
plans, of which 34 were first dispatched on that path; 3 were first
dispatched via standby refill and 25 plans reserved handoff slots. These are
correctness and mechanism checks, not a timed performance result.
The two-slot recompute probe witnessed one replacement while preserving the
32-token replacement and both 512-token victim targets.

On the same GPU, a 300 s prefix of the mixed-depth 0.6 trace run with
fast-track and standby, **without** proactive preemption, matched 650
completed prompt receipts at the same 134,144-token KV capacity. Native/Ours1
were 3426.40/4017.61 credit/s and completed 78/94 of 157 roots on time.
This prefix is a pilot, not an estimate of the full 1800 s workload.
The reverse-order 300 s pilot with guarded recompute gave
3426.40/4313.89 credit/s and 78/96 timely roots. The pilot orders and
transport revisions differed, so the two pilots are not a recompute
ablation. In the guarded pilot, among 432 successor requests with a
first-token observation in both arms, median Ours1-minus-native
time to first token was −6.29 s. This is a matched-subset diagnostic,
not an isolated fast-track effect. In both pilots, the first-stage
width-three shape `[3,1]` went
from four timely roots under native V1 to zero under Ours1 (nine
roots). Long waits before the first token were the primary symptom in
the guarded pilot. This shape also had zero timely roots under legacy
Ours1 on the full trace; the workload and FIT weights were not changed
to mask the limitation.

## GPU2 migration validation

Timed validation used Llama-3.1-8B-Instruct on one A40, the frozen
`stage112b_gpu2_mix304030_20261203_v1` study, 32 active slots,
2,048 batched tokens, and 17,582,522,368 KV bytes (134,144 tokens on each
arm). The measured scheduler and client were from `5327adb`; the run
used the same connection limit now set by `68ea1b2`. During the native
0.6 arm the launcher and client soft limit was raised from 1,024 to
65,536 before the old limit was approached: at most 322 native request
intervals were in flight before the change, and the native peak was 785.
Both traces were audited again with the improved offline comparator.

The complete 1,800 s 0.6 trace (native first, `--preemption` on Ours1)
had 1,080 arrivals in each arm. Native/Ours1 completed 540/656 chains
and finished 128/530 on time (11.85%/49.07%). Credit/s was
934.99/3,844.01 (**4.11×**). The large relative gain is specific to this
overloaded no-drain setting: native met very few deadlines for chains
arriving after the opening 300 s. Re-scoring the same raw traces with
a 300 s cutoff yields 3,461.98/4,338.12 credit/s (+25.31%); native
met no additional chain deadlines after the 900 s cutoff. Ours1
emitted fewer raw output tokens (690,090 vs 816,439);
the gain is in meeting workflow deadlines,
not model token throughput.

| Chain depth | Arrivals | Native timely | Ours1 timely |
| ---: | ---: | ---: | ---: |
| 2 | 108 | 6 | 0 |
| 3 | 216 | 36 | 100 |
| 4 | 432 | 48 | 204 |
| 5 | 108 | 12 | 94 |
| 6 | 216 | 26 | 132 |

Both arms matched all 4,454 common attempted inputs and all 3,085
common completed prompt-token receipts; raw traces reproduced the
credit counts. Median sampled GPU SM clocks were 1,680/1,605 MHz
and temperature was 77 °C in both arms. Eight of ten topologies gained
timely completions, but `[3,1]` fell from 6/108 to 0/108 and
`[3,2,1,1]` fell from 13/108 to 8/108. Both start with a three-member
stage. For `[3,1]`, 34 native roots got a first token for all three
first-stage members before the chain deadline vs zero under Ours1.
Wide root admission under load remains the clearest weakness.

The 300 s 0.8 prefix ran in reverse order (Ours1 first, also with
`--preemption`). Of 266 arrivals, native/Ours1 completed 52/115
chains and finished 38/112 on time (14.29%/42.11%). Credit/s
was 1,634.72/4,360.04 (**2.67×**); 892 common attempted inputs
and 446 common finished prompt receipts matched. The three- and
six-stage groups went from 11/55 to 25/55 and 0/42 to 22/42,
respectively, while `[3,1]` fell from 8/31 to 2/31. This is a
prefix only and does not estimate the full 0.8 workload.

The raw timed receipts are in run `ours1-vllm034-validation.KGBLwt`
(`full-0p6/PAIR.json`, `prefix-0p8/PAIR.json`, and each arm's
`http` trace and server log).
To recheck a completed pair without GPU usage:

```sh
python harness/vllm_v1/replay_http.py compare \
  /path/to/pair/native/http /path/to/pair/ours1/http
```

## Official-system comparison on GPU2

`run_official_pair.py` replays the same 0.4, 0.6 and 0.8 workflows for
1800 seconds per arm on GPU2, using the same model, planned arrivals,
prompts, declared generation caps, exact output counts, SLOs, and cutoff.
It compares full systems rather than isolating a scheduler with an
identical resource budget. Allow each system its own serving configuration
and record the measured resources in the results.

- Anew: unmodified scheduler and predictor from JITServe `ef3ab0c`, with
  the official `benchmark_rps.sh` serving flags (128 slots, GMAX 32,
  penalty 100, chunked prefill, native execution defaults including 8 GiB
  CPU swap and automatic GPU KV). Use the official QRF assets and the
  tracking repository's public DeepResearch training file at the path the
  official server expects. The only benchmark runtime wrappers are an
  output-stage exact length stop and read-only wire receipts.
- OursNew: `d145dff`, proactive zombie-only displacement, full-batch
  fast path, banking off, the tested 32 slots and 134,144 KV tokens. Use
  V1's default graph/compilation path if compatible, while retaining the
  synchronous non-speculative constraints of the exact replay scheduler.

Use the shared client timing and audit for timely-chain counts, credit/s
and first-stage latency. Official Anew policy drops are separately counted
and receive zero credit; technical errors fail the arm. This is a frozen
workflow replay with the official serving profile, not a reproduction of
JITServe's paper workload. The old 1-GiB equal-resource results are a
separate sensitivity condition, not part of this comparison.

## OursNew ablations on GPU1

`run_gpu1_ablations.py` uses the released OursNew policy, an exclusive GPU1, and one frozen
0.6-arrivals/s, 1800-second trace. Hold the final OursNew serving profile
and all other switches constant. Use a fresh full control at both ends
of the sequence to measure drift, and treat the existing 0.4/0.8 traces
as confirmation points for the largest effects, not tuning data.

| Area | One change per arm |
| --- | --- |
| Forecast and scoring (4) | No future critical path; no future work in density; unit timely reward instead of credited tokens; fixed decode time instead of measured speed |
| Admission (3) | Member-wise FIT packing, retaining the submission barrier; one-token instead of 50-token KV prediction; no 2x successor score boost |
| Continuity and planning (5) | No handoff reservation; no fast-track; no standby refill; no standby score floor; no FIT cooldown |
| Displacement and execution (3) | No proactive displacement; legacy live-victim rules with proactive displacement still on; no full-batch fast path |

Never disable allocator feasibility or the client stage barrier. For
the two execution variants keep the other validated tuning optimization
enabled. Record timely roots, credit/s, first-stage latency by width,
proactive versus native preemptions, and scheduler CPU p50/p95. Wide-bank
on is a separate trade-off because the full control already turns it off.
The launcher rejects occupancy or a GPU UUID mismatch. It verifies the
same serving flags across all 17 arms and saves each variant's comparison
against both full controls. Incomplete attempts are preserved on retry.

For the three-GPU continuation, `resume_ablation_matrix.py` keeps the
audited GPU1 arms and records a separate recovery receipt for the completed
cohort trial that failed only the original post-window teardown check.
New variants are compared only with full controls on their own physical
card, not against the original GPU1 scores. The final `SWEEP.json`
combines all 15 variants and keeps both comparisons when full controls drift.

## Single-component GPU2 sweep

`run_ablation_sweep.py` waits for the three main-rate audits, then replays
the same frozen 0.6 arrivals/s workload on GPU2 with 32 slots, fixed KV,
and a fresh 1800-second window per arm. There is one full control and 13
one-at-a-time variants; all arms leave wide banking off. Configuration,
frozen workload, FIT, and code hashes are recorded before launch. The
full control is also paired with the original 0.6 run to expose run-to-run
variation and check that the ablation harness preserves the inputs.
Each arm must emit an independent `ENGINE_CONFIG.json` from the engine
before the workload client starts; the launcher verifies the effective
mode, switches, FIT and scheduler hashes, and server process group.
`--ablation-startup-check` tests this handshake on GPU without replaying
the workload. Regular timed arms also check that the receipt is unchanged
after replay.

- Forecast: remove future critical path, remove future work, replace credited
  tokens with unit timely reward in ranking, or use a fixed 50 ms decode step.
- Admission: use member-wise packing in normal FIT admission (retain the
  complete-submission barrier and native capacity checks), shorten the KV
  reservation to one token, or remove the successor score multiplier.
- Continuity and replanning: remove fast-track, remove handoff reservation,
  remove standby refill, remove the standby score floor, remove the FIT
  cooldown, or disable proactive displacement.

Each variant is compared with the same full control. The pairing audits
shared request/prompt receipts and reports overall credit/s and timely rate,
per-topology metrics, and time to the last first-stage sibling's first
token for the wide shapes. Re-running the controller with identical inputs
reuses completed receipts and never overwrites an incomplete attempt.

### High-load tuning

`run_load_tuning.py` reuses the frozen 0.8 workload, vLLM 0.34.0, GPU2,
32 slots, and native KV capacity. It measures a fresh instrumented
baseline, then restricts proactive displacement to expired, failed,
or FIT-supported zero-probability cohorts. It tests the saturated
waiting-queue fast path on whichever policy wins that first pair.
Native KV preemption is unchanged. The fast path does not park or cancel
expired requests. Each trial is kept only if credit/s increases and the
number of timely chains does not decrease. `DECISIONS.json` records the
sequential choices; paired receipts also retain wide-root latency and
CPU scheduling and preemption telemetry for diagnosis.

The 0.8 replay on December 4, 2026 retained both changes. These are
single-run results, not a run-to-run confidence estimate:

| Arm | Timely / 1,440 | Credit/s | Full-batch CPU p50 / p95 |
| --- | ---: | ---: | ---: |
| Instrumented legacy baseline | 570 | 4755.11 | 1.48 / 12.41 ms |
| Zombie-only | 614 | 4764.91 | 2.06 / 9.18 ms |
| Zombie-only + fast path | 615 | 4781.24 | 0.63 / 6.90 ms |

FIT-positive proactive victims fell from 1,302 requests to zero.
The `[3,2,1,1]` subgroup lost timely roots (2, 1, then 0), so the
aggregate gain does not imply an improvement for all shapes. The final
combination is the scheduler default; `OURS1_V1_TUNING=baseline` or
the tuning controller's explicit arms can still reproduce the legacy
policy for comparison. Wide banking remains off by default.

## GPU2 wide-bank ablation

With `dad7678`, all 50 CPU checks passed in the pinned vLLM 0.34.0
environment. The long-path GPU2 smoke again completed 59 exact frozen
requests per arm and saw five guarded replacements. The 600 s prefix
of the frozen 0.6 workload (344 roots) then ran bank off followed by
bank on. Both arms used the same source, 32 slots, 134,144 KV tokens
and guarded preemption. The paired audit matched 1,593 attempted
inputs and 1,265 completed prompt receipts.

| Metric | Bank off | Bank on |
| --- | ---: | ---: |
| Credit/s | 4,813.14 | 4,758.48 |
| Timely roots / 344 | 212 | 192 |
| Timely `[3,1]` / 31 | 0 | 3 |
| Timely `[3,2,1,1]` / 41 | 12 | 20 |
| Timely width-one roots / 207 | 168 | 143 |
| Restricted mean first-stage wait, `[3,1]` (s) | 87.65 | 78.87 |
| Restricted mean first-stage wait, `[3,2,1,1]` (s) | 91.11 | 44.60 |
| Restricted mean first-stage wait, width-one roots (s) | 6.37 | 22.56 |

Banking improved both wide-root groups in this pair but reduced
aggregate credit/s by 1.14% and timely roots by 20. The on arm had
2,690 reserved slot-steps, of which 2,682 were empty, over 7,709 model
steps. Total empty slot-steps were 19,221 off and 20,948 on. This is one
ordered prefix, not a claim about the full trace or an order-reversed run.
Raw artifacts are in `ours1-event-ipc.P6QeZK/gpu2-r0p6-wide-bank-600s`.

### Trade-off (manuscript)

Wide-cohort slot banking trades aggregate SLO goodput for timely
completion of some wide stages. On one A40, in a 600-second paired
replay at 0.6 workflow arrivals/s with the same scheduler, enabling
banking increased timely completions from 0 to 3 out of 31 for
`[3,1]` and from 12 to 20 out of 41 for `[3,2,1,1]`. In contrast,
timely completions among workflows with a one-member first stage
fell from 168 to 143 out of 207, and overall credit/s fell by 1.14%.
We therefore disable banking by default while retaining it as an
option when timely service for wide cohorts matters more than
aggregate goodput. This comparison is from one trace prefix and one
run order; the effect need not generalize to other workloads.
