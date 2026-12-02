# Chain-SLO Scheduler (`ours1_clean` + O(1) Continuity & Standby Refill)

Whole-workflow SLO-aware scheduler for multi-stage LLM inference on top of vLLM / JitServe (`Anew` `ef3ab0c` baseline), purified in `stage101` and upgraded with O(1) Fast-Track Continuation, Quality-Gated Standby Refill, and Graduated Incumbent Hysteresis in `stage105/stage106`.

## Architecture Overview

`ours1` keeps only empirically verified positive-gain mechanisms across three decoupled layers:

- **D1 — Joint Whole-Workflow Valuation + Pure Frozen Natural-EOS FIT Bank** ([`programs/ours1/chain_forecast.py`](programs/ours1/chain_forecast.py))
  - Estimates remaining critical path, remaining work, and expected on-time credit density $R^{\text{on}} / W$ jointly across current and future stages.
  - Uses a 1,024-record frozen natural-EOS FIT donor bank ([`assets/OURS1_FIT_MODEL.json`](assets/OURS1_FIT_MODEL.json), `sha256=a1b0002c263f11af32041dc8ec720a9c323f693459fe08e028f583d3e13ba325`) with automatic domain-level fallback for unseen topologies.
  - Strictly conditions on empirical surviving donors whenever $\ge 1$ survivor exists; guarded residual backoff applies only when 0 survivors remain.
  - Zero online donor window and zero cold-start probing (static waiting cache hit rate reaches 34.9%–77.8% under load).

- **D2 — Working-Set Admission, Graduated Incumbent Hysteresis, Short-Horizon KV/Cohort, and Swap-Leak Prevention** ([`programs/ours1/chain_admission.py`](programs/ours1/chain_admission.py), [`programs/ours1/native_chain.py`](programs/ours1/native_chain.py))
  - Working-set curation (`selected` vs `hidden_waiting`) ranked by D1 expected credit density with **graduated incumbent hysteresis**: `incumbent_density_factor = 1.50` for active Stage-0 running/selected chains and `continued_incumbent_factor = 2.00` for Stage-1+ mid-chain incumbents (protecting sunk multi-stage progress and preventing `(1,3,1,1)` Stage-1 starvation while suppressing low-gain Stage-0 swap churn).
  - Lightweight bounded hard residency protection $P_t$ (`protection_tokens = 32`).
  - Short-horizon KV logical charging (`blocks(horizon=50)`) and whole-stage sibling Cohort admission.
  - End-to-end swap-leak prevention: expired/unreachable `RUNNING` chains force `RECOMPUTE` instead of `SWAP`, and already-`SWAPPED` chains that subsequently expire/become unreachable are reclaimed via a `NaiveBlockAllocator`-safe cross-pool CPU block release path (`_reclaim_swapped_group`).
  - Distinguishes `no_fit_donor` (native fallback) from all-FIT-supported zero-probability states (bounded single-chain best-effort without bypassing working-set filtering).

- **D3 — Throttled Replanning + O(1) Fast-Track Continuation & Quality-Gated Standby Refill** ([`programs/ours1/native_chain.py`](programs/ours1/native_chain.py))
  - Unified throttled underfull-arrival replanning (`enable_underfull_arrival_replan`, 15-tick cooldown), periodic replanning (`50` ticks), and empty-working-set replanning.
  - **O(1) Fast-Track Incumbent Continuation (`enable_fast_track_continuation`)**: active positively-admitted chains inherit freed slot(s) immediately upon Stage $s+1$ arrival (bypassing the 15-tick replan cooldown) with a 120ms in-flight stage-handoff reservation (`_in_flight_handoff_slots`) and atomic multi-sibling Cohort completeness checks, slashing Stage 1–3 inter-stage TTFT by **40%–76%**.
  - **O(k) Quality-Gated Standby Refill (`enable_standby_refill`, `standby_min_score_ratio = 0.85`)**: caches feasible un-admitted chains from the last full plan and promotes high-density Cohort/KV-fitting chains in microseconds whenever completions free batch slots, boosting 32-slot full-batch occupancy from 18%–27% to **52%–76%** with zero extra D1 replans.
  - Strict configuration key validation (`merge_config`) rejects unknown or obsolete keys with `ValueError`.

## Audited 4-Rate Dual-GPU Results (`stage106` vs `stage101` vs `Anew`)

Hardware & contract: `Llama-3.1-8B-Instruct`, `H = 1800s` no-drain, same-GPU measured vLLM default capacity `B = 12495` KV blocks, 1 GiB CPU swap, identical bit-for-bit replay workloads (`workload_sha256`) across 4 domains (`bbh`, `mathematics`, `pubmedqa`, `deepresearch`) × 4 topologies (`(1,1,1,1)`, `(1,3,1,1)`, `(2,2,1,1)`, `(3,2,1,1)`). All runs passed `AUDIT.json == PASS` (`violations = []`).

| Arrival Rate (req/s) | GPU / Roots | `Anew` Credit/s (Timely) | `stage101` Credit/s (Timely) | **`stage106` Credit/s (Timely)** | Gain vs `stage101` | Gain vs `Anew` | P95 Sched CPU (`Anew` → `stage106`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.2** | GPU0 / 360 | 2647.13 (338) | 2497.01 (325) | **2615.65 (336)** | **+4.75%** | -1.19% | 2.05 ms → **2.31 ms** |
| **0.4** | GPU1 / 720 | 2940.06 (402) | 3631.36 (476) | **3697.56 (497)** | **+1.82%** | **+25.76%** | 12.32 ms → **4.88 ms** |
| **0.6** | GPU0 / 1080 | 2598.63 (410) | 3375.41 (436) | 3322.60 (498)\* | -1.56%\* | **+27.86%** | 19.03 ms → **11.67 ms** |
| **0.8** | GPU1 / 1440 | 2374.75 (419) | 3249.50 (386) | **3397.44 (553)** | **+4.55%** | **+43.07%** | 24.81 ms → **14.11 ms** |
| **4-Rate Mean** | — | 2640.14 (1569) | 3188.32 (1623) | **3258.31 (1884)** | **+2.20%** | **+23.41%** | — |
| **0.4–0.8 Mean** | — | 2637.81 (1231) | 3418.76 (1298) | **3472.53 (1548)** | **+1.57%** | **+31.64%** | — |

\*Note: `stage106` at rate `0.6` experienced a slower host CPU/NUMA `schedutil` frequency (`pd_p50 = 64.3 ms` vs `48.3 ms` in `stage103`), yet still improved useful token ratio to `91.8%`, cut wasted tokens by `-44%` (`8.1% → 4.5%`), and achieved `498` timely chains (+62 vs `stage101`).

Raw audited summaries are archived in [`results/stage106_RESULTS.json`](results/stage106_RESULTS.json), [`results/stage106_SOURCE_BINDING.json`](results/stage106_SOURCE_BINDING.json), [`results/stage101_MAIN_RESULTS.json`](results/stage101_MAIN_RESULTS.json), and [`results/stage101_MAIN_PAIRS.csv`](results/stage101_MAIN_PAIRS.csv).

## Repository Layout

- `programs/ours1/` — Core scheduler (`chain_forecast.py`, `chain_admission.py`, `native_chain.py`, `install.py`, `__init__.py`).
- `assets/` — Frozen natural-EOS 1,024-record FIT bank (`OURS1_FIT_MODEL.json`) and disjoint task blocklist (`FIT_BLOCKLIST.json`).
- `harness/` — Workload builders (`workloads.py`, `build_stage97_data.py`, `generate_fit_bank.py`) and complete evaluation/audit runtime (`harness/runtime_pkg/`).
- `results/` — Audited `stage101` and `stage106` 4-rate artifacts.

## Running Unit Tests

```bash
PYTHONPATH=harness/runtime_pkg:programs python3 -m unittest -v harness/runtime_pkg/test_runtime.py
```
