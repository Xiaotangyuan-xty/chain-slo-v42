# A800 Formal 1800s Evaluation Results (2026-12-15)

All **117 formal 1800-second main runs + 6 V0-MP ablations + 11 V1 ablations** below are audited replays (`gate == PASS`, `swap_aborts == 0`) on A800-SXM4-80GB.
All **5 models** (`Llama-3.1-8B TP=1`, `Qwen2.5-14B TP=2`, `Qwen3-30B-A3B TP=2 MoE`, `Qwen2.5-32B TP=2`, `Llama-3.1-70B TP=4`) have **complete same-engine vLLM V0 (`0.6.3.post2`, `mbt=512`, `slots=128`, exact per-model KV block capacity)** comparisons across 6–7 systems.

- **Full structured metrics (117 main runs + 17 ablations, including per-domain & per-depth slices)**: [`SUMMARY_ALL_MODELS.json`](SUMMARY_ALL_MODELS.json)
- **Flat CSV table**: [`SUMMARY_ALL_MODELS.csv`](SUMMARY_ALL_MODELS.csv)
- **Llama-3.1-8B 7-system unified vLLM V0 summary**: [`SUMMARY_LLAMA8B_7SYS_V0.json`](SUMMARY_LLAMA8B_7SYS_V0.json)
- **Per-run audited JSON receipts (`SINGLE.json`, `RESULT.json`, `ENGINE_CONFIG.json`)**: [`receipts/`](receipts/)
- **Vanilla vLLM V0 (`0.6.3.post2`, multiprocess frontend, TP=1/2/4, ablation switches, zero-optimization Qwen3-MoE registration) adapter**: [`../../harness/vllm_v0_vanilla/`](../../harness/vllm_v0_vanilla/)

## 1. Llama-3.1-8B (TP=1) — 7-System Unified vLLM V0 (`gpu_blocks=28,214` / `451,424` KV tok)

All 7 systems run on vLLM V0 (`0.6.3.post2`); Scorpio runs its official vLLM V0 fork (`ldf+rej+gate1.0+credit`, calibrated on A800 with RMSE=0.653 ms and official OPT-125M predictor).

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

## 2. Qwen2.5-14B-Instruct (TP=2) — 6-System Unified vLLM V0 (`gpu_blocks=37,657` / `602,512` KV tok)

All 6 systems run on vLLM V0 (`0.6.3.post2`, `TP=2`, `mbt=512`, `custom_all_reduce_disabled=True`, exact `37,657` KV blocks).

| Rate (wf/s) | System | Engine | Credit/s | Timely / Arrived | Leakage | Out tok/s | Running / KV% | TPOT P50 / P95 (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1.6 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **16,219.78** | 2326/2880 (80.8%) | 1.87% | 1,186.2 | 63.7 / 11.92% | 55.3 / 59.3 |
| 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **10,455.56** | 1324/2880 (46.0%) | 9.89% | 810.5 | 69.1 / 16.12% | 81.8 / 109.3 |
| 1.6 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **7,637.21** | 1063/2880 (36.9%) | 39.11% | 940.3 | 80.1 / 17.64% | 81.0 / 111.7 |
| 1.6 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **2,574.50** | 346/2880 (12.0%) | 84.21% | 1,186.6 | 75.4 / 17.58% | 62.9 / 67.8 |
| 1.6 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **605.86** | 98/2880 (3.4%) | 93.69% | 749.4 | 84.7 / 47.9% | 110.0 / 140.2 |
| 1.6 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **1,306.12** | 181/2880 (6.3%) | 88.27% | 850.0 | 83.0 / 18.47% | 93.0 / 126.9 |
| 2.0 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **16,881.08** | 2604/3600 (72.3%) | 2.04% | 1,253.5 | 71.2 / 11.7% | 57.6 / 60.5 |
| 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **9,670.68** | 1254/3600 (34.8%) | 13.00% | 787.3 | 71.0 / 16.28% | 87.0 / 116.5 |
| 2.0 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **6,616.98** | 965/3600 (26.8%) | 45.37% | 942.9 | 86.5 / 17.83% | 90.4 / 109.9 |
| 2.0 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **1,119.32** | 161/3600 (4.5%) | 92.12% | 1,075.9 | 82.2 / 18.48% | 71.9 / 101.1 |
| 2.0 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **401.76** | 67/3600 (1.9%) | 95.91% | 773.2 | 87.2 / 48.72% | 109.3 / 147.2 |
| 2.0 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **613.62** | 93/3600 (2.6%) | 93.79% | 772.3 | 87.6 / 18.95% | 102.9 / 168.0 |
| 2.4 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **16,780.55** | 2817/4320 (65.2%) | 3.84% | 1,288.6 | 76.8 / 11.0% | 59.2 / 65.3 |
| 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **8,841.79** | 1042/4320 (24.1%) | 16.36% | 738.9 | 70.0 / 17.38% | 86.8 / 133.0 |
| 2.4 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **6,112.14** | 891/4320 (20.6%) | 49.29% | 951.7 | 89.5 / 17.62% | 89.2 / 125.5 |
| 2.4 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **999.54** | 157/4320 (3.6%) | 94.25% | 1,320.4 | 82.4 / 18.47% | 61.8 / 66.6 |
| 2.4 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **169.38** | 38/4320 (0.9%) | 97.72% | 612.1 | 96.5 / 51.36% | 125.3 / 261.3 |
| 2.4 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **673.30** | 114/4320 (2.6%) | 92.51% | 712.7 | 90.4 / 19.13% | 102.3 / 239.5 |

## 3. Qwen3-30B-A3B (TP=2 MoE) — 6-System Unified vLLM V0 (`gpu_blocks=55,383` / `886,128` KV tok)

`ours_v0_mp` and `fcfs_v0_mp` dynamically register the byte-identical `qwen3_moe.py` (SHA256 `3d07cc03...`) into unmodified `vllm_pre_built` (`0.6.3.post2`) with the same `hf-qwen3-overlay`, default `FusedMoE` config (`E=128,N=384`), `mbt=512`, and `custom_all_reduce_disabled=True` as JITServe/Sarathi/Autellix/LTR — zero MoE kernel optimizations.

| Rate (wf/s) | System | Engine | Credit/s | Timely / Arrived | Leakage | Out tok/s | Running / KV% | TPOT P50 / P95 (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1.6 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP + qwen3_moe) | **11,168.91** | 1671/2880 (58.0%) | 5.63% | 855.6 | 74.3 / 8.98% | 86.8 / 89.7 |
| 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2 + qwen3_moe) | **6,533.34** | 882/2880 (30.6%) | 17.49% | 563.5 | 71.1 / 10.74% | 124.8 / 152.2 |
| 1.6 | `ltr` | LTR (vLLM V0 0.6.3.post2 + qwen3_moe, SJF+QRF) | **3,068.09** | 462/2880 (16.0%) | 60.24% | 613.9 | 90.1 / 12.01% | 144.9 / 188.6 |
| 1.6 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP + qwen3_moe) | **704.83** | 109/2880 (3.8%) | 93.89% | 886.3 | 84.4 / 12.69% | 88.9 / 121.4 |
| 1.6 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2 + qwen3_moe) | **190.48** | 42/2880 (1.5%) | 96.26% | 418.8 | 98.3 / 13.6% | 223.4 / 371.2 |
| 1.6 | `autellix` | Autellix (vLLM V0 0.6.3.post2 + qwen3_moe, LAS) | **467.85** | 78/2880 (2.7%) | 94.05% | 631.4 | 92.8 / 13.25% | 144.0 / 203.3 |
| 2.0 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP + qwen3_moe) | **10,494.99** | 1749/3600 (48.6%) | 4.66% | 811.5 | 77.2 / 7.64% | 88.8 / 127.3 |
| 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2 + qwen3_moe) | **4,487.77** | 642/3600 (17.8%) | 35.69% | 522.9 | 79.7 / 11.31% | 144.9 / 209.6 |
| 2.0 | `ltr` | LTR (vLLM V0 0.6.3.post2 + qwen3_moe, SJF+QRF) | **2,278.02** | 346/3600 (9.6%) | 67.36% | 566.0 | 94.6 / 12.54% | 160.7 / 217.1 |
| 2.0 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP + qwen3_moe) | **448.52** | 75/3600 (2.1%) | 96.37% | 957.2 | 86.6 / 12.92% | 87.5 / 114.9 |
| 2.0 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2 + qwen3_moe) | **128.32** | 26/3600 (0.7%) | 98.15% | 570.3 | 96.7 / 13.63% | 158.1 / 232.6 |
| 2.0 | `autellix` | Autellix (vLLM V0 0.6.3.post2 + qwen3_moe, LAS) | **278.55** | 52/3600 (1.4%) | 96.28% | 611.9 | 97.0 / 13.7% | 152.8 / 218.1 |
| 2.4 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP + qwen3_moe) | **9,259.76** | 1615/4320 (37.4%) | 6.14% | 722.1 | 76.2 / 7.01% | 98.3 / 130.6 |
| 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2 + qwen3_moe) | **5,145.25** | 692/4320 (16.0%) | 25.48% | 497.3 | 75.6 / 11.12% | 141.2 / 235.1 |
| 2.4 | `ltr` | LTR (vLLM V0 0.6.3.post2 + qwen3_moe, SJF+QRF) | **1,633.34** | 243/4320 (5.6%) | 72.44% | 486.4 | 96.9 / 12.23% | 189.1 / 279.6 |
| 2.4 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP + qwen3_moe) | **386.06** | 73/4320 (1.7%) | 96.60% | 903.3 | 91.0 / 13.23% | 94.5 / 128.0 |
| 2.4 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2 + qwen3_moe) | **238.11** | 49/4320 (1.1%) | 96.92% | 636.4 | 98.2 / 13.66% | 145.6 / 212.2 |
| 2.4 | `autellix` | Autellix (vLLM V0 0.6.3.post2 + qwen3_moe, LAS) | **113.17** | 26/4320 (0.6%) | 98.31% | 560.6 | 101.7 / 13.86% | 165.9 / 274.9 |

## 4. Qwen2.5-32B-Instruct (TP=2) — 6-System Unified vLLM V0 (`gpu_blocks=19,650` / `314,400` KV tok)

All 6 systems run on vLLM V0 (`0.6.3.post2`, `TP=2`, `mbt=512`, `custom_all_reduce_disabled=True`, exact `19,650` KV blocks).

| Rate (wf/s) | System | Engine | Credit/s | Timely / Arrived | Leakage | Out tok/s | Running / KV% | TPOT P50 / P95 (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1.6 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **8,882.04** | 1341/2880 (46.6%) | 8.54% | 700.3 | 71.1 / 24.37% | 104.7 / 109.4 |
| 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **5,247.54** | 735/2880 (25.5%) | 26.59% | 522.1 | 72.4 / 29.68% | 141.9 / 178.6 |
| 1.6 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **3,377.48** | 512/2880 (17.8%) | 57.73% | 632.1 | 86.0 / 32.82% | 136.4 / 176.7 |
| 1.6 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **533.17** | 87/2880 (3.0%) | 94.84% | 804.7 | 83.5 / 35.02% | 107.0 / 109.5 |
| 1.6 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **361.24** | 66/2880 (2.3%) | 95.21% | 608.2 | 90.0 / 35.99% | 143.1 / 225.7 |
| 1.6 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **325.51** | 60/2880 (2.1%) | 95.41% | 573.6 | 90.9 / 36.26% | 167.1 / 210.0 |
| 2.0 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **9,099.95** | 1487/3600 (41.3%) | 7.27% | 711.4 | 72.0 / 21.48% | 104.5 / 108.0 |
| 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **5,286.02** | 731/3600 (20.3%) | 29.53% | 553.4 | 74.4 / 30.48% | 130.6 / 176.0 |
| 2.0 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **3,584.54** | 534/3600 (14.8%) | 59.45% | 712.3 | 90.3 / 33.31% | 126.8 / 159.2 |
| 2.0 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **295.59** | 55/3600 (1.5%) | 97.18% | 829.8 | 86.5 / 35.57% | 107.4 / 110.1 |
| 2.0 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **198.40** | 39/3600 (1.1%) | 97.46% | 632.3 | 90.6 / 36.45% | 140.9 / 204.3 |
| 2.0 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **265.40** | 50/3600 (1.4%) | 96.41% | 597.0 | 89.7 / 36.29% | 139.0 / 237.6 |
| 2.4 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **9,119.69** | 1587/4320 (36.7%) | 5.85% | 704.3 | 72.4 / 19.43% | 105.1 / 117.5 |
| 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **6,038.42** | 730/4320 (16.9%) | 16.98% | 505.3 | 65.7 / 31.02% | 126.2 / 169.8 |
| 2.4 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **2,715.71** | 382/4320 (8.8%) | 63.14% | 598.0 | 91.6 / 33.71% | 141.3 / 231.6 |
| 2.4 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **117.75** | 28/4320 (0.7%) | 98.80% | 802.0 | 92.1 / 36.62% | 116.8 / 146.0 |
| 2.4 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **130.02** | 31/4320 (0.7%) | 98.24% | 612.3 | 94.4 / 37.01% | 144.3 / 238.8 |
| 2.4 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **152.48** | 36/4320 (0.8%) | 97.91% | 603.9 | 94.9 / 37.12% | 148.3 / 257.0 |

## 5. Llama-3.1-70B-Instruct (TP=4) — 6-System Unified vLLM V0 (`gpu_blocks=29,425` / `470,800` KV tok)

All 6 systems run on vLLM V0 (`0.6.3.post2`, `TP=4`, `mbt=512`, `custom_all_reduce_disabled=True`, exact `29,425` KV blocks).

| Rate (wf/s) | System | Engine | Credit/s | Timely / Arrived | Leakage | Out tok/s | Running / KV% | TPOT P50 / P95 (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1.6 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **6,654.66** | 1019/2880 (35.4%) | 10.05% | 547.1 | 73.4 / 16.19% | 134.5 / 168.7 |
| 1.6 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **4,971.82** | 724/2880 (25.1%) | 26.85% | 514.2 | 76.6 / 19.45% | 151.4 / 184.4 |
| 1.6 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **2,804.16** | 455/2880 (15.8%) | 62.84% | 620.4 | 92.1 / 21.34% | 154.6 / 174.5 |
| 1.6 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **222.34** | 51/2880 (1.8%) | 96.90% | 601.0 | 96.2 / 23.85% | 172.4 / 198.8 |
| 1.6 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **139.75** | 31/2880 (1.1%) | 97.06% | 408.0 | 100.1 / 24.2% | 242.9 / 379.9 |
| 1.6 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **189.70** | 45/2880 (1.6%) | 97.16% | 559.5 | 96.2 / 23.9% | 175.6 / 227.9 |
| 2.0 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **6,992.24** | 1164/3600 (32.3%) | 10.71% | 582.1 | 74.3 / 15.15% | 134.1 / 137.9 |
| 2.0 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **3,724.66** | 590/3600 (16.4%) | 36.81% | 469.6 | 85.4 / 19.67% | 189.4 / 234.3 |
| 2.0 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **2,486.51** | 400/3600 (11.1%) | 66.68% | 622.1 | 95.7 / 22.08% | 156.5 / 196.3 |
| 2.0 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **169.69** | 35/3600 (1.0%) | 98.01% | 712.2 | 95.7 / 23.86% | 141.2 / 146.0 |
| 2.0 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **108.28** | 24/3600 (0.7%) | 98.41% | 573.5 | 97.4 / 24.17% | 167.0 / 232.1 |
| 2.0 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **129.44** | 28/3600 (0.8%) | 98.05% | 560.7 | 98.3 / 24.34% | 175.1 / 249.7 |
| 2.4 | `ours_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **6,193.76** | 1074/4320 (24.9%) | 11.31% | 517.0 | 74.0 / 14.07% | 137.7 / 204.7 |
| 2.4 | `jitserve` | JITServe (vLLM V0 0.6.3.post2) | **3,986.38** | 594/4320 (13.8%) | 34.89% | 468.4 | 78.4 / 19.69% | 172.7 / 220.8 |
| 2.4 | `ltr` | LTR (vLLM V0 0.6.3.post2, SJF+QRF) | **1,731.29** | 268/4320 (6.2%) | 71.42% | 509.4 | 97.0 / 21.56% | 175.0 / 301.6 |
| 2.4 | `fcfs_v0_mp` | vLLM V0 0.6.3.post2 (vanilla MP) | **103.47** | 26/4320 (0.6%) | 98.72% | 688.4 | 100.2 / 24.28% | 150.7 / 172.3 |
| 2.4 | `sarathi` | Sarathi-Serve (vLLM V0 0.6.3.post2, mbt=512) | **97.54** | 24/4320 (0.6%) | 98.41% | 532.5 | 103.5 / 24.65% | 191.1 / 290.4 |
| 2.4 | `autellix` | Autellix (vLLM V0 0.6.3.post2, LAS) | **97.54** | 24/4320 (0.6%) | 98.44% | 540.7 | 102.9 / 24.59% | 183.8 / 298.3 |

## 6. Unified vLLM V0-MP Additive & 2×2 Ablation Study — Llama-3.1-8B (2.0 & 2.4 wf/s, 1800s)

All ablations run on the exact same unmodified vLLM V0-MP (`0.6.3.post2`, `slots=128`, `mbt=512`, `gpu_blocks=28,214`) with runtime receipt assertions confirming exact component toggles (`B = HBM KV-BW Work`, `C = Stage-0 HBM KV-Knee Cap`).

| Rate (wf/s) | Config | B (`KV-BW Work`) | C (`KV-Knee Cap`) | Credit/s | Timely / Arrived | Leakage | Out tok/s | Running / KV% | TPOT P50 / P95 (ms) |
|---:|---|:-:|:-:|---:|---:|---:|---:|---:|---:|
| 2.0 | `Base` (`fcfs_v0_mp`) | OFF | OFF | **2,970.97** | 413/3600 (11.5%) | 85.03% | 1,497.6 | 82.0 / 23.8% | 54.0 / 56.1 |
| 2.0 | `+A` (`plus_a`) | OFF | OFF | **16,823.02** | 1930/3600 (53.6%) | 4.58% | 1,222.5 | 68.6 / 23.44% | 54.6 / 67.4 |
| 2.0 | `+AC` (`plus_ac`) | OFF | ON (`3,829`) | **14,949.42** | 1820/3600 (50.6%) | 1.58% | 1,026.8 | 41.6 / 14.31% | 39.9 / 50.9 |
| 2.0 | `+AB` (`plus_ab`) | ON (`957.25`) | OFF | **17,658.03** | 2639/3600 (73.3%) | 4.80% | 1,385.8 | 80.5 / 18.94% | 55.7 / 67.4 |
| 2.0 | `+ABC` (`ours_v0_mp`) | ON (`957.25`) | ON (`3,829`) | **18,573.95** | 2866/3600 (79.6%) | 1.50% | 1,423.0 | 62.7 / 13.53% | 44.0 / 51.0 |
| 2.4 | `Base` (`fcfs_v0_mp`) | OFF | OFF | **1,855.30** | 272/4320 (6.3%) | 90.80% | 1,550.2 | 84.6 / 24.22% | 54.1 / 57.2 |
| 2.4 | `+A` (`plus_a`) | OFF | OFF | **16,178.40** | 1769/4320 (41.0%) | 5.69% | 1,176.1 | 67.0 / 24.21% | 55.9 / 60.6 |
| 2.4 | `+AC` (`plus_ac`) | OFF | ON (`3,829`) | **14,024.09** | 1570/4320 (36.3%) | 1.56% | 941.7 | 39.2 / 14.5% | 40.6 / 52.3 |
| 2.4 | `+AB` (`plus_ab`) | ON (`957.25`) | OFF | **19,774.47** | 3133/4320 (72.5%) | 3.61% | 1,549.7 | 81.7 / 17.37% | 52.1 / 55.3 |
| 2.4 | `+ABC` (`ours_v0_mp`) | ON (`957.25`) | ON (`3,829`) | **19,410.80** | 3237/4320 (74.9%) | 1.37% | 1,513.4 | 71.0 / 13.19% | 47.1 / 53.2 |

## 7. Legacy vLLM V1 (`0.32.0`) Reference Runs (Archive)

| Model | TP | Rate (wf/s) | System | Credit/s | Timely / Arrived | Leakage | Out tok/s | TPOT P50 / P95 (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B | 1 | 1.6 | `fcfs_v1` | **3,648.51** | 510/2880 (17.7%) | 78.93% | 1,294.2 | 95.3 / 131.3 |
| Llama-3.1-8B | 1 | 1.6 | `ours_v1` | **17,086.83** | 2472/2880 (85.8%) | 1.56% | 1,289.7 | 43.5 / 68.1 |
| Llama-3.1-8B | 1 | 2.0 | `fcfs_v1` | **1,956.57** | 292/3600 (8.1%) | 88.96% | 1,353.4 | 93.0 / 126.0 |
| Llama-3.1-8B | 1 | 2.0 | `ours_v1` | **18,327.61** | 2830/3600 (78.6%) | 1.72% | 1,407.7 | 45.8 / 71.3 |
| Llama-3.1-8B | 1 | 2.4 | `fcfs_v1` | **1,327.93** | 208/4320 (4.8%) | 92.59% | 1,400.2 | 89.6 / 119.2 |
| Llama-3.1-8B | 1 | 2.4 | `ours_v1` | **19,242.71** | 3228/4320 (74.7%) | 1.68% | 1,510.1 | 48.1 / 78.5 |
| Qwen2.5-14B-Instruct | 2 | 1.6 | `fcfs_v1` | **2,413.85** | 337/2880 (11.7%) | 84.86% | 1,166.4 | 106.8 / 143.5 |
| Qwen2.5-14B-Instruct | 2 | 1.6 | `ours_v1` | **16,218.64** | 2335/2880 (81.1%) | 2.31% | 1,195.7 | 55.6 / 90.6 |
| Qwen2.5-14B-Instruct | 2 | 2.0 | `fcfs_v1` | **1,323.99** | 200/3600 (5.6%) | 91.81% | 1,213.4 | 103.9 / 139.5 |
| Qwen2.5-14B-Instruct | 2 | 2.0 | `ours_v1` | **16,846.14** | 2625/3600 (72.9%) | 2.93% | 1,272.0 | 60.3 / 101.5 |
| Qwen2.5-14B-Instruct | 2 | 2.4 | `fcfs_v1` | **903.78** | 152/4320 (3.5%) | 94.47% | 1,255.4 | 100.4 / 131.6 |
| Qwen2.5-14B-Instruct | 2 | 2.4 | `ours_v1` | **17,583.83** | 2957/4320 (68.5%) | 3.22% | 1,351.6 | 64.0 / 109.6 |
| Qwen3-30B-A3B | 2 | 1.6 | `fcfs_v1` | **14,869.95** | 1916/2880 (66.5%) | 33.68% | 1,576.7 | 76.9 / 97.5 |
| Qwen3-30B-A3B | 2 | 1.6 | `ours_v1` | **20,949.03** | 2678/2880 (93.0%) | 2.50% | 1,516.4 | 44.2 / 65.6 |
| Qwen3-30B-A3B | 2 | 2.0 | `fcfs_v1` | **4,895.66** | 661/3600 (18.4%) | 78.63% | 1,649.6 | 76.3 / 96.7 |
| Qwen3-30B-A3B | 2 | 2.0 | `ours_v1` | **22,642.14** | 3089/3600 (85.8%) | 2.64% | 1,660.8 | 51.1 / 81.3 |
| Qwen3-30B-A3B | 2 | 2.4 | `fcfs_v1` | **2,664.00** | 371/4320 (8.6%) | 88.42% | 1,695.4 | 74.1 / 93.6 |
| Qwen3-30B-A3B | 2 | 2.4 | `ours_v1` | **23,475.27** | 3438/4320 (79.6%) | 2.77% | 1,743.5 | 54.4 / 86.2 |
| Llama-3.1-70B-Instruct | 4 | 1.6 | `fcfs_v1` | **241.25** | 56/2880 (1.9%) | 97.18% | 705.1 | 176.8 / 238.2 |
| Llama-3.1-70B-Instruct | 4 | 1.6 | `ours_v1` | **7,109.42** | 1203/2880 (41.8%) | 13.75% | 619.7 | 200.0 / 293.8 |
| Llama-3.1-70B-Instruct | 4 | 2.0 | `fcfs_v1` | **155.90** | 36/3600 (1.0%) | 98.20% | 720.8 | 174.7 / 238.7 |
| Llama-3.1-70B-Instruct | 4 | 2.0 | `ours_v1` | **6,914.43** | 1255/3600 (34.9%) | 15.51% | 617.4 | 203.5 / 305.1 |
| Llama-3.1-70B-Instruct | 4 | 2.4 | `fcfs_v1` | **112.75** | 29/4320 (0.7%) | 98.72% | 745.8 | 169.0 / 231.5 |
| Llama-3.1-70B-Instruct | 4 | 2.4 | `ours_v1` | **6,845.07** | 1307/4320 (30.2%) | 16.23% | 623.3 | 201.8 / 292.4 |

## 8. Legacy Ours v2 Ablations — Llama-3.1-8B (2.0 wf/s, 1800s, vLLM V1 Archive)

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
