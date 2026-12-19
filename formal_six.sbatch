#!/bin/bash
set -euo pipefail
# Submit from the frozen snapshot. Memory per CPU is capped at 2 GiB here.
if [[ ${1:-} == --submit || ${1:-} == --dry-run ]]; then
  mode=$1
  shift
  case ${1:-} in
    llama3.1-8) tp=1; cpus=16; memory=32G ;;
    Qwen2.5-14B-Instruct|Qwen2.5-32B-Instruct|Qwen3-30B-A3B) tp=2; cpus=32; memory=64G ;;
    Llama-3.1-70B-Instruct) tp=4; cpus=128; memory=256G ;;
    *) echo "Unsupported model" >&2; exit 2 ;;
  esac
  [[ $# -ge 2 && $# -le 3 && ${2:-} =~ ^(6|8)$ ]] || exit 2
  case ${3:-formal} in
    smoke) limit=01:30:00 ;;
    formal) limit=12:00:00 ;;
    *) exit 2 ;;
  esac
  cd "$(dirname "$0")"
  unset SNAPSHOT_DIR
  command=(sbatch --parsable -p gpu-test -N1 -n1 --gres="gpu:a800:$tp"
           --cpus-per-task="$cpus" --mem="$memory" --time="$limit" --job-name="six-${3:-formal}"
           --export=ALL formal_six.sbatch "$@")
  if [[ $mode == --dry-run ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
  fi
  exec "${command[@]}"
fi
: "${SLURM_JOB_ID:?Use bash formal_six.sbatch --submit MODEL RATE smoke|formal}"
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
