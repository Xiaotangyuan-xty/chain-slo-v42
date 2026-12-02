# Chain-SLO Scheduler (`ours1_clean`)

Whole-workflow SLO-aware scheduler for multi-stage LLM inference on top of vLLM / JitServe (`Anew` `ef3ab0c` baseline), purified and audited in `stage101`.

## Architecture Overview

`ours1_clean` keeps only empirically verified positive-gain mechanisms across three decoupled layers:

- **D1 — Joint Whole-Workflow Valuation + Pure Frozen Natural-EOS FIT Bank** ([`programs/ours1/chain_forecast.py`](programs/ours1/chain_forecast.py))
  - Estimates remaining critical path, remaining work, and expected on-time credit density $R^{\text{on}} / W$ jointly across current and future stages.
  - Uses a 1,024-record frozen natural-EOS FIT donor bank ([`assets/OURS1_FIT_MODEL.json`](assets/OURS1_FIT_MODEL.json), `sha256=a1b0002c263f11af32041dc8ec720a9c323f693459fe08e028f583d3e13ba325`) with automatic domain-level fallback for unseen topologies.
  - Strictly conditions on empirical surviving donors whenever $\ge 1$ survivor exists; guarded residual backoff applies only when 0 survivors remain.
  - Zero online donor window and zero cold-start probing (eliminates cache thrash; static waiting cache hit rate reaches 34.9%–77.8% under load).

- **D2 — Working-Set Admission, Bounded Residency Protection, Short-Horizon KV/Cohort, and Swap-Leak Prevention** ([`programs/ours1/chain_admission.py`](programs/ours1/chain_admission.py), [`programs/ours1/native_chain.py`](programs/ours1/native_chain.py))
  - Working-set curation (`selected` vs `hidden_waiting`) ranked by D1 expected credit density with incumbent hysteresis (`1.25x`).
  - Lightweight bounded hard residency protection $P_t$ (`protection_tokens = 32`).
  - Short-horizon KV logical charging (`blocks(horizon=50)`) and whole-stage sibling Cohort admission.
  - End-to-end swap-leak prevention: expired/unreachable `RUNNING` chains force `RECOMPUTE` instead of `SWAP`, and already-`SWAPPED` chains that subsequently expire/become unreachable are reclaimed via a `NaiveBlockAllocator`-safe cross-pool CPU block release path (`_reclaim_swapped_group`).
  - Distinguishes `no_fit_donor` (native fallback) from all-FIT-supported zero-probability states (bounded single-chain best-effort without bypassing working-set filtering).

- **D3 — Streamlined Throttled Replanning** ([`programs/ours1/native_chain.py`](programs/ours1/native_chain.py))
  - Unified throttled underfull-arrival replanning (`enable_underfull_arrival_replan`, 15-tick cooldown, gated by `len(selected & live) < max_num_seqs`, with separate root/successor telemetry), periodic replanning (`50` ticks), and empty-working-set replanning.
  - Removes unthrottled per-sibling replan storms, cutting P95 scheduler CPU by **5.6×–6.3×** vs unthrottled replanning and **2.8×–3.4×** vs `Anew`.
  - Strict configuration key validation (`merge_config`) rejects unknown or obsolete keys with `ValueError`.

## Audited 4-Rate Dual-GPU Results (`stage101`)

Hardware & contract: `Llama-3.1-8B-Instruct`, `H = 1800s` no-drain, same-GPU measured vLLM default capacity `B = 12495` KV blocks, 1 GiB CPU swap, paired identical replay workloads across 4 domains (`bbh`, `mathematics`, `pubmedqa`, `deepresearch`) × 4 topologies (`(1,1,1,1)`, `(1,3,1,1)`, `(2,2,1,1)`, `(3,2,1,1)`). All 8 formal runs passed technical audit (`MAIN_TECHNICAL_GATE = PASS`, `same_cell = True`, `violations = []`).

| Arrival Rate (req/s) | GPU / Roots | `Anew` Credit/s (Timely) | `ours1_clean` Credit/s (Timely) | Gain vs `Anew` | P95 Sched CPU (`Anew` → `ours1_clean`) | Total Sched CPU (`Anew` → `ours1_clean`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.2** | GPU0 / 360 | 2647.13 (338) | 2497.01 (325) | -5.67% | 2.05 ms → 2.33 ms | 35.3 s → 39.7 s |
| **0.4** | GPU1 / 720 | 2940.06 (402) | **3631.36 (476)** | **+23.51%** | 12.32 ms → **4.39 ms** | 115.7 s → **65.0 s** |
| **0.6** | GPU0 / 1080 | 2598.63 (410) | **3375.41 (436)** | **+29.89%** | 19.03 ms → **5.60 ms** | 154.9 s → **82.0 s** |
| **0.8** | GPU1 / 1440 | 2374.75 (419) | **3249.50 (386)** | **+36.84%** | 24.81 ms → **7.41 ms** | 181.6 s → **96.9 s** |
| **Mean** | — | **2640.14** (1569 total) | **3188.32** (1623 total) | **+20.76%** | — | — |

Raw audited summaries are archived in [`results/stage101_MAIN_RESULTS.json`](results/stage101_MAIN_RESULTS.json) and [`results/stage101_MAIN_PAIRS.csv`](results/stage101_MAIN_PAIRS.csv).

## Repository Layout

- `programs/ours1/` — Core purified scheduler (`chain_forecast.py`, `chain_admission.py`, `native_chain.py`, `install.py`, `__init__.py`).
- `assets/` — Frozen natural-EOS 1,024-record FIT bank (`OURS1_FIT_MODEL.json`) and disjoint task blocklist (`FIT_BLOCKLIST.json`).
- `harness/` — Workload builders (`workloads.py`, `build_stage97_data.py`, `generate_fit_bank.py`) and complete paired evaluation/audit runtime (`harness/runtime_pkg/`).
- `results/` — Audited `stage101` 4-rate paired comparison artifacts.

## Running Unit Tests

```bash
PYTHONPATH=harness/runtime_pkg:programs python3 -m unittest -v harness/runtime_pkg/test_runtime.py
```
