#!/bin/bash
set -euo pipefail
ulimit -n 65536
snapshot_dir=${SNAPSHOT_DIR:-${SLURM_SUBMIT_DIR:?formal jobs require a snapshot working directory}}
set +u
source /mnt/nvme1/xty/env.sh
set -u
unset PYTHONPATH RAY_ADDRESS VLLM_USE_V1 OURS_POLICY_FLAGS
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
cd "$snapshot_dir"
test -f formal_six.py && test -d programs && test -d harness/vllm_v0_vanilla && test -d harness/vllm_v1
experiment=$(cd "$snapshot_dir/.." && pwd -P)
mkdir -p "$experiment/results"
model=$1
rate=$2
out=$experiment/results/${model}_r${rate}_six_j${SLURM_JOB_ID}
extra=()
if [[ ${3:-formal} == smoke ]]; then
  extra+=(--smoke --window 180)
else
  extra+=(--window 1800)
fi
/mnt/nvme1/xty/venv-vllm032/bin/python -B formal_six.py \
  --model "$model" --rate "$rate" --out "$out" "${extra[@]}"
