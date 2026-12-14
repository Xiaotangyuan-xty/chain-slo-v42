# A800 Formal 1800s Evaluation Results (2026-12-14)

All runs below are 1800-second audited replays (`gate == PASS`, `swap_aborts == 0`) on A800-SXM4-80GB.

- **Full structured metrics (54 formal runs + 11 ablations, including per-domain & per-depth slices)**: [`SUMMARY_ALL_MODELS.json`](SUMMARY_ALL_MODELS.json)
- **Flat CSV table**: [`SUMMARY_ALL_MODELS.csv`](SUMMARY_ALL_MODELS.csv)
- **Llama-3.1-8B 7-system unified vLLM V0 summary**: [`SUMMARY_LLAMA8B_7SYS_V0.json`](SUMMARY_LLAMA8B_7SYS_V0.json)
- **Per-run audited JSON receipts (`SINGLE.json`, `RESULT.json`, `ENGINE_CONFIG.json`)**: [`receipts/`](receipts/)
- **Vanilla vLLM V0 (`0.6.3.post2`, multiprocess frontend) adapter**: [`../../harness/vllm_v0_vanilla/`](../../harness/vllm_v0_vanilla/)

## 1. Unified vLLM V0 (`0.6.3.post2`) 7-System Comparison — Llama-3.1-8B (TP=1)

All 7 systems run on the same vLLM V0 (`0.6.3.post2`, ~451k KV token capacity, `swap_aborts=0`) engine generation; Scorpio runs its official vLLM V0 fork (`ldf+rej+gate1.0+credit`, calibrated on A800 with RMSE=0.653 ms and official OPT-125M predictor).

| Rate (wf/s) | System | Engine | Credit/s | Timely / Arrived | Leakage | Out tok/s | Running / KV% | TPOT P50 / P95 (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1.6 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **17,603.20** | 2507/2880 (87.0%) | 1.27% | 1,320.1 | 54.4 / 13.61% | 41.0 / 49.7 |
| 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **13,876.24** | 1783/2880 (61.9%) | 8.40% | 1,085.1 | 73.1 / 22.03% | 66.1 / 76.2 |
| 1.6 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **9,657.25** | 1346/2880 (46.7%) | 34.95% | 1,125.9 | 82.2 / 23.26% | 71.0 / 89.5 |
| 1.6 | `scorpio` | Scorpio (vLLM V0 fork, LDF+Rej+Gate+Credit) | **5,800.35** | 908/2880 (31.5%) | 50.88% | 942.9 | 125.0 / 32.28% | 133.2 / 224.6 |
| 1.6 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **6,615.99** | 865/2880 (30.0%) | 66.19% | 1,440.3 | 76.5 / 22.86% | 52.7 / 54.9 |
| 1.6 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **3,129.37** | 438/2880 (15.2%) | 79.68% | 1,163.4 | 81.6 / 23.65% | 69.8 / 79.7 |
| 1.6 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **2,311.49** | 323/2880 (11.2%) | 82.96% | 1,040.1 | 84.2 / 24.04% | 78.1 / 112.9 |
| 2.0 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **18,573.95** | 2866/3600 (79.6%) | 1.50% | 1,423.0 | 62.7 / 13.53% | 44.0 / 51.0 |
| 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **13,135.12** | 1707/3600 (47.4%) | 9.19% | 1,044.5 | 74.7 / 22.28% | 68.4 / 86.0 |
| 2.0 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **9,937.29** | 1399/3600 (38.9%) | 34.85% | 1,183.2 | 86.6 / 23.96% | 71.7 / 84.0 |
| 2.0 | `scorpio` | Scorpio (vLLM V0 fork, LDF+Rej+Gate+Credit) | **6,047.34** | 923/3600 (25.6%) | 52.67% | 1,036.0 | 126.2 / 32.12% | 125.5 / 187.6 |
| 2.0 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **2,970.97** | 413/3600 (11.5%) | 85.03% | 1,497.6 | 82.0 / 23.8% | 54.0 / 56.1 |
| 2.0 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **1,101.15** | 167/3600 (4.6%) | 90.42% | 908.4 | 90.3 / 25.07% | 87.3 / 158.4 |
| 2.0 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **1,502.45** | 220/3600 (6.1%) | 88.31% | 1,001.9 | 88.2 / 24.89% | 77.5 / 151.6 |
| 2.4 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **19,410.80** | 3237/4320 (74.9%) | 1.37% | 1,513.4 | 71.0 / 13.19% | 47.1 / 53.2 |
| 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **11,414.83** | 1295/4320 (30.0%) | 12.46% | 924.5 | 72.0 / 23.99% | 72.4 / 105.4 |
| 2.4 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **8,252.97** | 1211/4320 (28.0%) | 41.93% | 1,136.1 | 93.0 / 23.69% | 73.2 / 128.2 |
| 2.4 | `scorpio` | Scorpio (vLLM V0 fork, LDF+Rej+Gate+Credit) | **5,301.27** | 882/4320 (20.4%) | 59.40% | 1,084.2 | 126.2 / 29.95% | 118.3 / 184.4 |
| 2.4 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **1,855.30** | 272/4320 (6.3%) | 90.80% | 1,550.2 | 84.6 / 24.22% | 54.1 / 57.2 |
| 2.4 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **878.95** | 146/4320 (3.4%) | 93.20% | 1,027.8 | 91.6 / 25.1% | 78.0 / 131.9 |
| 2.4 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **885.51** | 148/4320 (3.4%) | 92.46% | 938.7 | 92.5 / 25.34% | 85.0 / 182.7 |

### 1b. Legacy vLLM V1 (`0.32.0`) Reference Runs — Llama-3.1-8B (TP=1)

| Rate (wf/s) | System | Engine | Credit/s | Timely / Arrived | Leakage | Out tok/s | Running / KV% | TPOT P50 / P95 (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1.6 | `fcfs_v1` | vLLM V1 0.32.0 | **3,648.51** | 510/2880 (17.7%) | 78.93% | 1,294.2 | 121.1 / 36.13% | 95.3 / 131.3 |
| 1.6 | `ours_v1` | vLLM V1 0.32.0 | **17,086.83** | 2472/2880 (85.8%) | 1.56% | 1,289.7 | 56.4 / 14.13% | 43.5 / 68.1 |
| 2.0 | `fcfs_v1` | vLLM V1 0.32.0 | **1,956.57** | 292/3600 (8.1%) | 88.96% | 1,353.4 | 125.5 / 36.87% | 93.0 / 126.0 |
| 2.0 | `ours_v1` | vLLM V1 0.32.0 | **18,327.61** | 2830/3600 (78.6%) | 1.72% | 1,407.7 | 64.6 / 14.24% | 45.8 / 71.3 |
| 2.4 | `fcfs_v1` | vLLM V1 0.32.0 | **1,327.93** | 208/4320 (4.8%) | 92.59% | 1,400.2 | 125.4 / 36.03% | 89.6 / 119.2 |
| 2.4 | `ours_v1` | vLLM V1 0.32.0 | **19,242.71** | 3228/4320 (74.7%) | 1.68% | 1,510.1 | 73.5 / 13.71% | 48.1 / 78.5 |

## 2. Multi-Model Scaling (Qwen2.5-14B TP=2, Qwen3-30B-A3B TP=2 MoE, Llama-3.1-70B TP=4)

> **Engine Note**: In the current multi-model table below, `fcfs_v1` and `ours_v1` ran on **vLLM V1 (`0.32.0`, `mbt=2048`, piecewise CUDA graphs)**, whereas `jitserve` ran on **vLLM V0 (`0.6.3.post2`, `mbt=512`, `jitserve-native`)** — including `Qwen3-30B-A3B`, which uses JITServe's V0 `qwen3_moe` implementation (`custom_all_reduce_disabled=true`, previously mislabeled as V1 adapter). Because V0 drops out of CUDA graphs on mixed chunked-prefill steps and incurs higher MoE/AllReduce overhead, same-engine vLLM V0 unification for 14B/30B/70B is planned next (P1).

| Model | TP | Rate (wf/s) | System | Engine | Credit/s | Timely / Arrived | Leakage | Out tok/s | TPOT P50 / P95 (ms) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-14B-Instruct | 2 | 1.6 | `fcfs_v1` | vLLM V1 0.32.0 | **2,413.85** | 337/2880 (11.7%) | 84.86% | 1,166.4 | 106.8 / 143.5 |
| Qwen2.5-14B-Instruct | 2 | 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **10,455.56** | 1324/2880 (46.0%) | 9.89% | 810.5 | 81.8 / 109.3 |
| Qwen2.5-14B-Instruct | 2 | 1.6 | `ours_v1` | vLLM V1 0.32.0 | **16,218.64** | 2335/2880 (81.1%) | 2.31% | 1,195.7 | 55.6 / 90.6 |
| Qwen2.5-14B-Instruct | 2 | 2.0 | `fcfs_v1` | vLLM V1 0.32.0 | **1,323.99** | 200/3600 (5.6%) | 91.81% | 1,213.4 | 103.9 / 139.5 |
| Qwen2.5-14B-Instruct | 2 | 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **9,670.68** | 1254/3600 (34.8%) | 13.00% | 787.3 | 87.0 / 116.5 |
| Qwen2.5-14B-Instruct | 2 | 2.0 | `ours_v1` | vLLM V1 0.32.0 | **16,846.14** | 2625/3600 (72.9%) | 2.93% | 1,272.0 | 60.3 / 101.5 |
| Qwen2.5-14B-Instruct | 2 | 2.4 | `fcfs_v1` | vLLM V1 0.32.0 | **903.78** | 152/4320 (3.5%) | 94.47% | 1,255.4 | 100.4 / 131.6 |
| Qwen2.5-14B-Instruct | 2 | 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **8,841.79** | 1042/4320 (24.1%) | 16.36% | 738.9 | 86.8 / 133.0 |
| Qwen2.5-14B-Instruct | 2 | 2.4 | `ours_v1` | vLLM V1 0.32.0 | **17,583.83** | 2957/4320 (68.5%) | 3.22% | 1,351.6 | 64.0 / 109.6 |
| Qwen3-30B-A3B | 2 | 1.6 | `fcfs_v1` | vLLM V1 0.32.0 | **14,869.95** | 1916/2880 (66.5%) | 33.68% | 1,576.7 | 76.9 / 97.5 |
| Qwen3-30B-A3B | 2 | 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2 + qwen3_moe) | **6,533.34** | 882/2880 (30.6%) | 17.49% | 563.5 | 124.8 / 152.2 |
| Qwen3-30B-A3B | 2 | 1.6 | `ours_v1` | vLLM V1 0.32.0 | **20,949.03** | 2678/2880 (93.0%) | 2.50% | 1,516.4 | 44.2 / 65.6 |
| Qwen3-30B-A3B | 2 | 2.0 | `fcfs_v1` | vLLM V1 0.32.0 | **4,895.66** | 661/3600 (18.4%) | 78.63% | 1,649.6 | 76.3 / 96.7 |
| Qwen3-30B-A3B | 2 | 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2 + qwen3_moe) | **4,487.77** | 642/3600 (17.8%) | 35.69% | 522.9 | 144.9 / 209.6 |
| Qwen3-30B-A3B | 2 | 2.0 | `ours_v1` | vLLM V1 0.32.0 | **22,642.14** | 3089/3600 (85.8%) | 2.64% | 1,660.8 | 51.1 / 81.3 |
| Qwen3-30B-A3B | 2 | 2.4 | `fcfs_v1` | vLLM V1 0.32.0 | **2,664.00** | 371/4320 (8.6%) | 88.42% | 1,695.4 | 74.1 / 93.6 |
| Qwen3-30B-A3B | 2 | 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2 + qwen3_moe) | **5,145.25** | 692/4320 (16.0%) | 25.48% | 497.3 | 141.2 / 235.1 |
| Qwen3-30B-A3B | 2 | 2.4 | `ours_v1` | vLLM V1 0.32.0 | **23,475.27** | 3438/4320 (79.6%) | 2.77% | 1,743.5 | 54.4 / 86.2 |
| Llama-3.1-70B-Instruct | 4 | 1.6 | `fcfs_v1` | vLLM V1 0.32.0 | **241.25** | 56/2880 (1.9%) | 97.18% | 705.1 | 176.8 / 238.2 |
| Llama-3.1-70B-Instruct | 4 | 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **4,971.82** | 724/2880 (25.1%) | 26.85% | 514.2 | 151.4 / 184.4 |
| Llama-3.1-70B-Instruct | 4 | 1.6 | `ours_v1` | vLLM V1 0.32.0 | **7,109.42** | 1203/2880 (41.8%) | 13.75% | 619.7 | 200.0 / 293.8 |
| Llama-3.1-70B-Instruct | 4 | 2.0 | `fcfs_v1` | vLLM V1 0.32.0 | **155.90** | 36/3600 (1.0%) | 98.20% | 720.8 | 174.7 / 238.7 |
| Llama-3.1-70B-Instruct | 4 | 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **3,724.66** | 590/3600 (16.4%) | 36.81% | 469.6 | 189.4 / 234.3 |
| Llama-3.1-70B-Instruct | 4 | 2.0 | `ours_v1` | vLLM V1 0.32.0 | **6,914.43** | 1255/3600 (34.9%) | 15.51% | 617.4 | 203.5 / 305.1 |
| Llama-3.1-70B-Instruct | 4 | 2.4 | `fcfs_v1` | vLLM V1 0.32.0 | **112.75** | 29/4320 (0.7%) | 98.72% | 745.8 | 169.0 / 231.5 |
| Llama-3.1-70B-Instruct | 4 | 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **3,986.38** | 594/4320 (13.8%) | 34.89% | 468.4 | 172.7 / 220.8 |
| Llama-3.1-70B-Instruct | 4 | 2.4 | `ours_v1` | vLLM V1 0.32.0 | **6,845.07** | 1307/4320 (30.2%) | 16.23% | 623.3 | 201.8 / 292.4 |

## 3. Ours v2 Ablations — Llama-3.1-8B (2.0 wf/s, 1800s, vLLM V1)

| Ablation | Credit/s | Timely / Arrived | Out tok/s | Gate |
|---|---:|---:|---:|---|
| `abl_no_future_credit_j850` | **18,410.40** | 2924/3600 (81.2%) | 1,433.7 | PASS |
| `abl_no_median_gate_j856` | **18,387.63** | 2841/3600 (78.9%) | 1,413.8 | PASS |
| `abl_fixed_decode_j855` | **18,293.33** | 2846/3600 (79.1%) | 1,405.9 | PASS |
| `myopic_stage_j864` | **18,270.81** | 2880/3600 (80.0%) | 1,442.3 | PASS |
| `abl_no_future_critical_j852` | **18,106.81** | 2854/3600 (79.3%) | 1,416.1 | PASS |
| `slo0p5_full_v2_j867` | **17,129.23** | 2588/3600 (71.9%) | 1,335.7 | PASS |
| `abl_no_kv_knee_cap_j851` | **16,573.44** | 2369/3600 (65.8%) | 1,276.3 | PASS |
| `no_future_work_j863` | **16,447.21** | 2400/3600 (66.7%) | 1,203.1 | PASS |
| `slo0p5_no_future_critical_j869` | **16,204.68** | 2582/3600 (71.7%) | 1,389.5 | PASS |
| `v1_slots64_j862` | **15,455.41** | 2308/3600 (64.1%) | 1,233.8 | PASS |
| `abl_no_kv_bw_work_j857` | **14,771.42** | 1860/3600 (51.7%) | 1,018.7 | PASS |
