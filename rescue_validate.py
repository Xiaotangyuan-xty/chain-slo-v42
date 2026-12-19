"""Audit actual idle-rescue completions, preemptions and bounded retention."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from formal_pair import ARTIFACT, COMMIT, PYTHON, ROOT, STUDY, audit_artifact, dump
from harness.replay_http import audited_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ttl", type=float, default=15.0)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID", "").isdecimal():
        raise ValueError("rescue validation must run in a Slurm allocation")
    args.study = args.study.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False)
    run_dir = args.out / "run"
    subprocess.run(["sha256sum", "--quiet", "-c", "sources.sha256"], cwd=ROOT, check=True)
    audit_artifact()
    source_hash = hashlib.sha256((ROOT / "sources.sha256").read_bytes()).hexdigest()
    gpu = subprocess.check_output(["slurm-gpu-uuids"], text=True).strip()
    command = [
        str(PYTHON), "-B", str(ROOT / "harness/vllm_v0_vanilla/run_anew_policy_tp.py"),
        "--policy", "ours", "--model", "/mnt/nvme1/models/llama3.1-8",
        "--study", str(args.study), "--workload", str(args.study / "WORKLOAD.json"),
        "--window", "1800", "--out", str(run_dir), "--gpu-uuids", gpu, "--tp", "1",
        "--artifact", str(ARTIFACT), "--client-python", str(PYTHON),
        "--programs-dir", str(ROOT / "programs"), "--harness-dir", str(ROOT / "harness"),
        "--max-model-len", "8192", "--kv-knee-cap-ratio", "1.0",
        "--fit-path", str(STUDY / "assets/OURS1_FIT_MODEL_MIXED_V1.json"),
        "--idle-rescue", "--rescue-ttl", str(args.ttl),
    ]
    with (args.out / "launcher.out").open("x") as stdout, (args.out / "launcher.err").open("x") as stderr:
        subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
    result = json.loads((run_dir / "SINGLE.json").read_text())
    audited_trace(run_dir / "http")
    assert result["gate"] == "PASS" and result["swap_aborts"] == 0
    runtime = result["runtime"]
    assert runtime["idle_rescue"] and runtime["rescue_ttl_seconds"] == args.ttl
    assert runtime["gpu_uuids"] == [gpu] and runtime["native_stop"]
    assert runtime["latency_tbt_gate"] and not runtime["fast_track"]
    assert result["manifest"]["window_seconds"] == 1800
    assert (args.out / "launcher.err").stat().st_size == 0
    lines = [line for line in (run_dir / "server.log").read_text().splitlines()
             if "Ours rescue request=" in line]
    events = [line.split("Ours rescue request=", 1)[1] for line in lines]
    outcomes = result["metrics"]["all"]["outcomes"]
    assert sum(" retained " in event for event in events) == 3
    assert sum(" scheduled" in event for event in events) == 2
    assert outcomes["rescue_preempted"]["roots"] == 1
    assert outcomes["rescue_expired"]["roots"] == 1
    assert outcomes["slo_miss"]["roots"] == 1
    for reason in ("rescue_completed", "rescue_preempted", "rescue_expired"):
        assert any(f"outcome={reason} " in event for event in events)
    assert outcomes["rescue_preempted"]["weighted_tokens"] > 0
    assert outcomes["slo_miss"]["weighted_tokens"] > 0
    assert outcomes["rescue_expired"]["weighted_tokens"] == 0
    assert not result["policy_outcomes"].get("engine_abort")
    roots = json.loads((run_dir / "http/ROOTS.json").read_text())
    rescued = roots[3]
    assert rescued["status"] == "COMPLETE" and rescued["end"] > rescued["deadline"]
    assert rescued["stages"][0][0]["output_tokens"] == 16
    audit_artifact()
    report = dict(gate="PASS", artifact_commit=COMMIT, source_hash=source_hash,
                  slurm_job_id=os.environ["SLURM_JOB_ID"], ttl=args.ttl,
                  rescue_events=events, metrics=result["metrics"]["all"])
    dump(args.out / "audit_pass.json", report)
    print("RESCUE_FUNCTIONAL_PASS", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
