#!/bin/bash
set -euo pipefail
ulimit -n 65536
set +u
source /mnt/nvme1/xty/env.sh
set -u
unset PYTHONPATH RAY_ADDRESS VLLM_USE_V1 OURS_POLICY_FLAGS
export OURS_TRACE_FIT=1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
base=/mnt/nvme1/xty
py=$base/venv-vllm032/bin/python
model=$1
tp=$2
ctx=$3
shift 3
extra=()
if [[ $model == Qwen3* ]]; then
 extra=(--hf-overlay "$base/runs/a800_sarathi_artifact_main_20261212_v1.zOWQHpcv/hf-qwen3-overlay")
fi
for split in "$@"; do
 study=$split
 window=240
 costs=()
 if [[ $split == base || $split == calibrated ]]; then
    study=mixed
    window=180
    unset OURS_TRACE_FIT
    if [[ $split == calibrated ]]; then
        costs=(--cost-profile "$PWD/profiles/$model.json")
    fi
 fi
 "$py" -B harness/vllm_v0_vanilla/run_anew_policy_tp.py --policy ours \
 --study "$PWD/$study" --workload "$PWD/$study/WORKLOAD.json" --window "$window" "${costs[@]}" \
 --fit-path "$base/studies/mixed_llm_v1_20261216/assets/OURS1_FIT_MODEL_MIXED_V1.json" \
 --model "/mnt/nvme1/models/$model" --gpu-uuids "$(slurm-gpu-uuids)" --tp "$tp" \
 --artifact "$base/jitserve_official_anew" --client-python "$py" --max-model-len "$ctx" \
 --out "$PWD/${model}_${split}_$SLURM_JOB_ID" --programs-dir "$PWD/programs" \
 --harness-dir "$PWD/harness/vllm_v1" "${extra[@]}"
done
