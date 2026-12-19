#!/bin/bash
set -euo pipefail
mkdir -p logs formal
repo=/mnt/nvme1/xty/jitserve_official_anew
export OURS_ARTIFACT_FIT=/mnt/nvme1/xty/studies/mixed_llm_v1_20261216/assets/OURS1_FIT_MODEL_MIXED_V1.json
export PYTHONPATH="$PWD/programs:$PWD/harness:$PWD/harness/vllm_v0_vanilla:$repo:$repo/third_party/vllm"
py=$repo/.venv/bin/python
"$py" -B ablation_manifest.py
"$py" -B -m unittest test_formal_six
"$py" -B -m unittest discover -s programs -p 'test_*.py'
"$py" -B -m unittest discover -s calibration -p 'test_*.py'
"$py" -B -m unittest discover -s harness -p 'test_*.py'
"$py" -B -m unittest discover -s harness/vllm_v0_vanilla -p 'test_*.py'
sha256sum --quiet -c sources.sha256
