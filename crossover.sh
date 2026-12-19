#!/bin/bash
set -euo pipefail
export ABLATION_ROOT="$SLURM_SUBMIT_DIR"
cd "$ABLATION_ROOT"
rate=$((6 + 2 * (SLURM_ARRAY_TASK_ID % 2)))
case $((SLURM_ARRAY_TASK_ID / 2)) in
    0) arms=(full B E) ;;
    1) arms=(B E full) ;;
    2) arms=(E full B) ;;
esac
for arm in "${arms[@]}"; do
    bash ablation_run.sh formal ours_jit "$rate" "$arm"
    python3 -B ablation_summary.py
done
