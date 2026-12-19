#!/bin/bash
set -euo pipefail
ulimit -n 65536
set +u
source /mnt/nvme1/xty/env.sh
set -u
unset PYTHONPATH RAY_ADDRESS VLLM_USE_V1 OURS_POLICY_FLAGS
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
cd "${SLURM_SUBMIT_DIR:?rescue validation requires a snapshot working directory}"
experiment=$(cd .. && pwd)
study=$experiment/rescue_study_v5
if [[ ! -f "$study/WORKLOAD.json" ]]; then
    /mnt/nvme1/xty/venv-vllm032/bin/python -B rescue_probe.py "$study"
fi
mkdir -p "$experiment/results"
/mnt/nvme1/xty/venv-vllm032/bin/python -B rescue_validate.py --study "$study" --out "$experiment/results/rescue_functional_j${SLURM_JOB_ID}"
