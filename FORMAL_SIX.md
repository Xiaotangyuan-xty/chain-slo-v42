# Six-method formal runner

The primary arms use the same JITServe artifact commit and the same modified vLLM base.

```text
ours       Ours-JIT
jitserve   official JITServe
vllm       FCFS with chunked prefill disabled
sarathi    FCFS with chunked prefill enabled
ltr        SJF with the official QRF predictor
autellix   LAS
```

Each arm runs in sequence on one Slurm allocation. The runner checks the GPU UUIDs, TP size, context, batched-token limit, 128 request slots, policy class, baseline mode, Ours-JIT flags, workload manifest, source manifest, and JITServe artifact cleanliness. The vLLM-FCFS arm uses a context-sized `max_num_batched_tokens` because the pinned vLLM rejects a smaller value when chunked prefill is disabled. The other five arms use 512.

Run smoke first for one model and arrival rate.

```bash
sbatch --export=ALL formal_six.sbatch llama3.1-8 6 smoke
```

The complete smoke matrix is five models by two rates. Formal runs use the 1800-second window.

```bash
sbatch --export=ALL formal_six.sbatch llama3.1-8 6 formal
```

Each output directory contains `SIX_CONFIG.json`, one directory per arm, `SIX_RESULT.json`, `SIX_RESULT.csv`, and `audit_pass.json`. The six-method summary is generated with `six_summary.py` after all formal directories are complete.
