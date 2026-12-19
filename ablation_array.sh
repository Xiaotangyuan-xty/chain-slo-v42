#!/bin/bash
set -euo pipefail
export ABLATION_ROOT="$SLURM_SUBMIT_DIR"
cd "$ABLATION_ROOT"
cases=("$@")
case_id=${cases[SLURM_ARRAY_TASK_ID]}
variant=${case_id%:*}
rate=${case_id#*:}
bash ablation_run.sh formal ours_jit "$rate" "$variant"
python3 -B ablation_summary.py
