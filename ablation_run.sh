#!/bin/bash
set -euo pipefail
[[ $(id -un) == xty ]]
ulimit -n 65536
set +u
source /mnt/nvme1/xty/env.sh
set -u
unset PYTHONPATH RAY_ADDRESS VLLM_USE_V1
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
root=${ABLATION_ROOT:?ABLATION_ROOT must be set}
cd "$root"
study=/mnt/nvme1/xty/studies/mixed_llm_v1_20261216
client=/mnt/nvme1/xty/venv-vllm032/bin/python
repo=/mnt/nvme1/xty/jitserve_official_anew
phase=$1
arm=$2
rate=$3
variant=$4
model_id=ll8
model=/mnt/nvme1/models/llama3.1-8
tp=1
window=1800
extra=()
if [[ $phase == smoke ]]; then
 window=180
 extra=(--smoke)
elif [[ $phase == stress ]]; then
 window=60
fi
sha256sum --quiet -c sources.sha256
gpus=$(slurm-gpu-uuids)
out=$root/$phase/${model_id}_${variant}_r${rate}_j${SLURM_JOB_ID}_a${MIX_ATTEMPT:-1}
wl=$study/cases_wf20fixed/mix771_r${rate}p0/WORKLOAD.json
echo "$(date) $variant $arm $rate $gpus $out"
common=(--model "$model" --study "$study" --workload "$wl" --window "$window" --out "$out" --tp "$tp" "${extra[@]}")
case "$arm" in
 fcfs)
  "$client" -B "$root"/harness/vllm_v1/run_sarathi_artifact.py --artifact "$repo" "${common[@]}"
  ;;
 jitserve)
  "$client" -B "$root"/harness/vllm_v1/run_sarathi_artifact.py --artifact "$repo" --jitserve-assets /mnt/nvme1/xty/jitserve_assets "${common[@]}"
  ;;
 ours_jit)
  export REPLAY_ALLOW_SMOKE_INCOMPLETE=1
  kv=full
  planner=full
  expiry=both
  visibility=planner
  v3=a
  fast_arg=()
  case "$variant" in
   full) export OURS_POLICY_FLAGS="" ;;
   A|B|C|AB|AC|BC|ABC|D|BD|CD|BCD|E|BE|DE|BDE) export OURS_POLICY_FLAGS=$variant ;;
   fast_track) fast_arg=(--fast-track) ;;
   queue_all) visibility=all ;;
   waiting_only) expiry=waiting_only ;;
   running_only) expiry=running_only ;;
   expiry_off) expiry=off ;;
   myopic) planner=myopic_stage ;;
   no_future_credit) planner=no_future_credit ;;
   no_future_work) planner=no_future_work ;;
   no_future_critical) planner=no_future_critical ;;
   no_successor_boost) planner=no_successor_boost ;;
   no_cohort_packing) planner=no_cohort_packing ;;
   no_standby_refill) planner=no_standby_refill ;;
   v3_off) v3=off ;;
   kv_bw_off) kv=plus_ac ;;
   kv_cap_off) kv=plus_ab ;;
   kv_both_off) kv=plus_a ;;
   *) echo "unknown variant: $variant" >&2; exit 2 ;;
  esac
  "$client" -B "$root"/harness/vllm_v0_vanilla/run_anew_policy_tp.py --policy ours \
   --programs-dir "$root/programs" --max-model-len 8192 --gpu-uuids "$gpus" --artifact "$repo" \
   --jitserve-assets /mnt/nvme1/xty/jitserve_assets --client-python "$client" --harness-dir "$root/harness" \
   --policy-flags "${OURS_POLICY_FLAGS:-}" \
   --ablation "$kv" --v3 "$v3" --planner-ablation "$planner" --expiry-mode "$expiry" \
   --native-visibility "$visibility" "${fast_arg[@]}" --kv-knee-cap-ratio 1.0 "${common[@]}"
  ;;
 *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
"$client" -B "$root"/ablation_verify.py "$out" "$model_id" "$arm" "$rate" "$phase" "$variant"
