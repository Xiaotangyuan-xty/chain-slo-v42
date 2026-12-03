# Chain-SLO Scheduler (`ours1` — Event-Driven Whole-Workflow SLO Scheduler)

Whole-workflow SLO-aware scheduler for multi-stage LLM inference on top of vLLM / JitServe (`Anew` `ef3ab0c` baseline), purified in `stage101`, upgraded with O(1) Fast-Track Continuation, Quality-Gated Standby Refill, and Graduated Incumbent Hysteresis in `stage105/stage106`, simplified to **pure event-driven replanning** (`enable_periodic_replan = False`) in `stage109`, and further refined in `stage111b` by fixing missed cooldown/full-batch arrivals (`last_planned_members`) and removing the redundant hard residency lock $P_t$ (`enable_residency_protection = False`).

## Architecture Overview

`ours1` keeps only empirically verified positive-gain mechanisms across three decoupled layers:

- **D1 — Joint Whole-Workflow Valuation + Pure Frozen Natural-EOS FIT Bank** ([`programs/ours1/chain_forecast.py`](programs/ours1/chain_forecast.py))
  - Estimates remaining critical path, remaining work, and expected on-time credit density $R^{\text{on}} / W$ jointly across current and future stages (with zero-overhead `include_future_work` / `include_future_critical` ablation toggles).
  - Uses a 1,024-record frozen natural-EOS FIT donor bank ([`assets/OURS1_FIT_MODEL.json`](assets/OURS1_FIT_MODEL.json), `sha256=a1b0002c263f11af32041dc8ec720a9c323f693459fe08e028f583d3e13ba325`) with automatic domain-level fallback for unseen topologies.
  - Strictly conditions on empirical surviving donors whenever $\ge 1$ survivor exists; guarded residual backoff applies only when 0 survivors remain.
  - Zero online donor window and zero cold-start probing (static waiting cache hit rate reaches 34.9%–77.8% under load).

- **D2 — Working-Set Admission, Graduated Incumbent Hysteresis, Short-Horizon KV/Cohort, and Swap-Leak Prevention** ([`programs/ours1/chain_admission.py`](programs/ours1/chain_admission.py), [`programs/ours1/native_chain.py`](programs/ours1/native_chain.py))
  - Working-set curation (`selected` vs `hidden_waiting`) ranked by D1 expected credit density with **graduated incumbent hysteresis**: `incumbent_density_factor = 1.50` for active Stage-0 running/selected chains and `continued_incumbent_factor = 2.00` for Stage-1+ mid-chain incumbents (protecting sunk multi-stage progress and replacing the redundant hard residency lock $P_t$, whose removal gained `+3.56%` at 0.8 on GPU2 and lifted the 0.4–0.8 mean to `3553.82`).
  - Short-horizon KV logical charging (`blocks(horizon=50)`) and whole-stage sibling Cohort admission.
  - End-to-end swap-leak prevention: expired/unreachable `RUNNING` chains force `RECOMPUTE` instead of `SWAP`, and already-`SWAPPED` chains that subsequently expire/become unreachable are reclaimed via a `NaiveBlockAllocator`-safe cross-pool CPU block release path (`_reclaim_swapped_group`).
  - Distinguishes `no_fit_donor` (native fallback) from all-FIT-supported zero-probability states (bounded single-chain best-effort without bypassing working-set filtering).

- **D3 — Pure Event-Driven Replanning + O(1) Fast-Track Continuation & Quality-Gated Standby Refill** ([`programs/ours1/native_chain.py`](programs/ours1/native_chain.py))
  - **Pure event-driven replanning** (`enable_periodic_replan = False`): tracks unplanned arrivals against `last_planned_members` (updated only on executed replans and fast-track admissions, never swallowing cooldown or full-batch arrivals) with a 15-tick cooldown, one-shot standby-exhaustion guard, and empty-working-set trigger.
  - **O(1) Fast-Track Incumbent Continuation (`enable_fast_track_continuation`)**: active positively-admitted chains inherit freed slot(s) immediately upon Stage $s+1$ arrival (bypassing replan cooldown) with a 120ms in-flight stage-handoff reservation (`_in_flight_handoff_slots`) and atomic multi-sibling Cohort completeness checks, slashing Stage 1–3 inter-stage TTFT by **40%–76%** and preventing swap storms (`-12.08%` credit/s drop & `+135%` swaps when ablated).
  - **O(k) Quality-Gated Standby Refill (`enable_standby_refill`, `standby_min_score_ratio = 0.85`)**: caches feasible un-admitted chains from the last full plan and promotes high-density Cohort/KV-fitting chains in microseconds whenever completions free batch slots (`+30.6%` timely chains at 0.8 vs no standby).
  - Strict configuration key validation (`merge_config`) rejects unknown or obsolete keys with `ValueError`.

## Audited Results (`stage111b` vs `stage109` vs `stage106` vs `stage101` vs `Anew`)

Hardware & contract: `Llama-3.1-8B-Instruct`, `H = 1800s` no-drain, measured vLLM default capacity `B = 12495` KV blocks, 1 GiB CPU swap, identical bit-for-bit replay workloads (`workload_sha256`) across 4 domains (`bbh`, `mathematics`, `pubmedqa`, `deepresearch`) × 4 topologies (`(1,1,1,1)`, `(1,3,1,1)`, `(2,2,1,1)`, `(3,2,1,1)`). All runs passed `AUDIT.json == PASS` (`violations = []`).

| Arrival Rate (req/s) | Roots | `Anew` Credit/s (Timely) | `stage101` Credit/s (Timely) | `stage109` Event-Driven Credit/s (Timely) | **`stage111b` Fixed-ED + No-$P_t$ Credit/s (Timely)** | Gain vs `Anew` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.2** | 360 | 2647.13 (338) | 2497.01 (325) | 2612.77 (336) | — | — |
| **0.4** | 720 | 2940.06 (402) | 3631.36 (476) | 3711.94 (494) | **3727.57 (492)** | **+26.79%** |
| **0.6** | 1080 | 2598.63 (410) | 3375.41 (436) | 3552.12 (522) | **3513.50 (516)** | **+35.21%** |
| **0.8** | 1440 | 2374.75 (419) | 3249.50 (386) | 3353.72 (533) | **3420.40 (530)** | **+44.03%** |
| **0.4–0.8 Mean** | — | 2637.81 (1231) | 3418.76 (1298) | 3539.26 (1549) | **3553.82 (1538)** | **+34.73%** |

Raw audited summaries are archived in [`results/stage111b_RESULTS.json`](results/stage111b_RESULTS.json), [`results/stage111b_SOURCE_BINDING.json`](results/stage111b_SOURCE_BINDING.json), [`results/stage110_GPU2_ABLATION_RESULTS.json`](results/stage110_GPU2_ABLATION_RESULTS.json), [`results/stage109_RESULTS.json`](results/stage109_RESULTS.json), [`results/stage108_ABLATION_RESULTS.json`](results/stage108_ABLATION_RESULTS.json), [`results/stage106_RESULTS.json`](results/stage106_RESULTS.json), and [`results/stage101_MAIN_RESULTS.json`](results/stage101_MAIN_RESULTS.json).

## Repository Layout

- `programs/ours1/` — Core scheduler (`chain_forecast.py`, `chain_admission.py`, `native_chain.py`, `install.py`, `__init__.py`).
- `assets/` — Frozen natural-EOS 1,024-record FIT bank (`OURS1_FIT_MODEL.json`) and disjoint task blocklist (`FIT_BLOCKLIST.json`).
- `harness/` — Workload builders (`workloads.py`, `build_stage97_data.py`, `generate_fit_bank.py`) and complete evaluation/audit runtime (`harness/runtime_pkg/`).
- `results/` — Audited `stage101`, `stage106`, `stage108` (16-case ablation), and `stage109` (event-driven 4-rate) artifacts.

## Running Unit Tests

For the separate vLLM 0.34.0 port, see [V1 integration and smoke checks](harness/vllm_v1/README.md).
The command below is for the original JITServe backend.

```bash
PYTHONPATH=harness/runtime_pkg:programs python3 -m unittest -v harness/runtime_pkg/test_runtime.py
```
