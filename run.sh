#!/bin/bash
set -euo pipefail
[[ $(id -un) == xty ]]
ulimit -n 65536
set +u
source /mnt/nvme1/xty/env.sh
set -u
unset PYTHONPATH RAY_ADDRESS VLLM_USE_V1
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
root=/mnt/nvme1/xty/runs/mix771_ours_jit_20261217.OtIM48lx
cd "$root"
study=/mnt/nvme1/xty/studies/mixed_llm_v1_20261216
client=/mnt/nvme1/xty/venv-vllm032/bin/python
repo=/mnt/nvme1/xty/jitserve_official_anew
v0=/mnt/nvme1/xty/runs/a800_ours_v0_vanilla_20261214
phase=$1
model_id=ll8
model=/mnt/nvme1/models/llama3.1-8
tp=1
adapter=$root
idx=$SLURM_ARRAY_TASK_ID
arms=(ours_jit ours_v0 jitserve)
arm=${arms[idx%3]}
rate=$2
window=1800
extra=()
if [[ $phase == smoke ]]; then
 window=180
 extra=(--smoke)
elif [[ $phase == stress ]]; then
 window=60
elif [[ $phase == formal ]]; then
 "$client" -B gate.py
fi
sha256sum --quiet -c sources.sha256
gpus=$(slurm-gpu-uuids)
out=$root/$phase/${model_id}_${arm}_r${rate}_j${SLURM_JOB_ID}_a${MIX_ATTEMPT:-1}
wl=$study/cases_wf20fixed/mix771_r${rate}p0/WORKLOAD.json
echo "$(date) $model_id $arm $rate $gpus $out"
common=(--model "$model" --study "$study" --workload "$wl" --window "$window" --out "$out" --tp "$tp" "${extra[@]}")
case "$arm" in
 ours_v0|native_v0)
 opts=()
 if ((tp>1)); then opts+=(--disable-custom-all-reduce); fi
 if [[ $arm == ours_v0 ]]; then
  opts+=(--ablation full --domain-agnostic --v3 a --urgency-lambda 0 --kv-knee-cap-ratio 1.0)
 fi
 "$client" -B "$adapter"/harness/vllm_v0_vanilla/run_v0_vanilla.py --mode "$arm" --gpu-uuids "$gpus" --v0-python "$repo/.venv/bin/python" --client-python "$client" \
  --vanilla-vllm-pkg "$v0/vanilla_vllm_pkg" --expected-vllm-root "$repo/.venv/lib/python3.12/site-packages/vllm_pre_built" \
  --programs-dir "$root/programs" --harness-dir "$adapter/harness" --fit-path "$study/assets/OURS1_FIT_MODEL_MIXED_V1.json" \
  --slots 128 --max-num-batched-tokens 512 --memory 0.90 "${opts[@]}" "${common[@]}";;
 jitserve|sarathi)
 opts=()
 if [[ $arm == jitserve ]]; then opts+=(--jitserve-assets /mnt/nvme1/xty/jitserve_assets); fi
 "$client" -B "$adapter"/harness/vllm_v1/run_sarathi_artifact.py --artifact "$repo" "${opts[@]}" "${common[@]}";;
 ours_jit)
 "$client" -B "$adapter"/harness/vllm_v0_vanilla/run_anew_policy_tp.py --policy ours --programs-dir "$root/programs" --max-model-len 8192 --gpu-uuids "$gpus" --artifact "$repo" \
 --jitserve-assets /mnt/nvme1/xty/jitserve_assets --client-python "$client" --harness-dir "$adapter/harness" "${common[@]}";;
esac
"$client" -B verify.py "$out" "$model_id" "$arm" "$rate" "$phase"
