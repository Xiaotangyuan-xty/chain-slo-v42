"""Run immutable Ours-JIT arms sequentially on the same Slurm GPU allocation."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from harness.replay_http import audited_trace, compare


ROOT = Path(__file__).resolve().parent
ARTIFACT = Path("/mnt/nvme1/xty/jitserve_official_anew")
STUDY = Path("/mnt/nvme1/xty/studies/mixed_llm_v1_20261216")
PYTHON = Path("/mnt/nvme1/xty/venv-vllm032/bin/python")
COMMIT = "ef3ab0c3f3cf42baa6dc3f928bee7675c2efa0c6"
MODELS = {
    "llama3.1-8": (1, 8192),
    "Qwen2.5-14B-Instruct": (2, 12288),
    "Qwen2.5-32B-Instruct": (2, 12288),
    "Qwen3-30B-A3B": (2, 12288),
    "Llama-3.1-70B-Instruct": (4, 8192),
}
ARMS = {
    "baseline": {},
    "baseline_repeat": {},
    "jitserve": {"backend": "jitserve"},
    "sarathi": {"backend": "fcfs", "baseline_mode": "sarathi"},
    "vllm": {"backend": "fcfs", "baseline_mode": "vllm"},
    "fcfs": {"backend": "fcfs", "baseline_mode": "sarathi"},
    "ltr": {"backend": "ltr"},
    "autellix": {"backend": "autellix"},
    "calibrated": {"cost_profile": True},
    "calibrated_repeat": {"cost_profile": True},
    "rescue": {"idle_rescue": True},
    "expiry_core": {"planner_ablation": "myopic_stage", "kv": "plus_a", "v3": "off"},
    "workflow_core": {"kv": "plus_a", "v3": "off"},
    "kv_core": {"v3": "off"},
    "ttft_only": {"latency_tbt_gate": "ttft_only"},
    "expiry_off": {"expiry_mode": "off"},
    "waiting_only": {"expiry_mode": "waiting_only"},
    "running_only": {"expiry_mode": "running_only"},
    "myopic": {"planner_ablation": "myopic_stage"},
    "no_future_critical": {"planner_ablation": "no_future_critical"},
    "no_future_work": {"planner_ablation": "no_future_work"},
    "no_future_credit": {"planner_ablation": "no_future_credit"},
    "no_successor_boost": {"planner_ablation": "no_successor_boost"},
    "no_standby_refill": {"planner_ablation": "no_standby_refill"},
    "v3_off": {"v3": "off"},
    "kv_bw_off": {"kv": "plus_ac"},
    "kv_cap_off": {"kv": "plus_ab"},
    "kv_both_off": {"kv": "plus_a"},
    "queue_all": {"native_visibility": "all"},
}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def audit_artifact():
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(ARTIFACT), *args], text=True,
        ).strip()
    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain"):
        raise ValueError("the native JITServe artifact changed")


def metrics(result):
    all_metrics = result["metrics"]["all"]
    window = result["manifest"]["window_seconds"]
    weighted = all_metrics["weighted_tokens"]
    decode = all_metrics["emitted_tokens"]
    return {
        "raw_per_second": (weighted - 7 * decode) / window,
        "weighted_per_second": weighted / window,
        "goodput_per_second": all_metrics["credit_per_second"],
        "request_goodput_per_second": all_metrics["timely"] / window,
        "leakage": all_metrics["leakage"],
        "timely_rate": all_metrics["timely_rate"],
        "timely_roots": all_metrics["timely"],
        "arrived": all_metrics["arrived"],
        "prefill_tokens": weighted - 8 * decode,
        "decode_tokens": decode,
        "outcomes": all_metrics["outcomes"],
        "gpu_uuids": result["runtime"]["gpu_uuids"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--rate", type=int, choices=(6, 8), required=True)
    parser.add_argument("--arms", nargs=2, choices=tuple(ARMS), default=("baseline", "calibrated"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID", "").isdecimal():
        raise ValueError("formal pairs must run in a Slurm allocation")
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False)
    tp, context = MODELS[args.model]
    gpus = subprocess.check_output(["slurm-gpu-uuids"], text=True).strip().split(",")
    if len(gpus) != tp or len(set(gpus)) != tp:
        raise ValueError("Slurm GPU allocation does not match the model")
    subprocess.run(["sha256sum", "--quiet", "-c", "sources.sha256"], cwd=ROOT, check=True)
    audit_artifact()
    source_hash = hashlib.sha256((ROOT / "sources.sha256").read_bytes()).hexdigest()
    workload = STUDY / f"cases_wf20fixed/mix771_r{args.rate}p0/WORKLOAD.json"
    model_path = Path("/mnt/nvme1/models") / args.model
    report = {"model": args.model, "rate": args.rate, "tp": tp, "context": context,
              "window": 1800, "source_hash": source_hash, "artifact_commit": COMMIT,
              "slurm_job_id": os.environ["SLURM_JOB_ID"], "arms": list(args.arms)}
    dump(args.out / "PAIR_CONFIG.json", report)
    rows = []
    for position, arm in enumerate(args.arms):
        out = args.out / arm
        backend = ARMS[arm].get("backend", "ours")
        command = [
            str(PYTHON), "-B", str(ROOT / "harness/vllm_v0_vanilla/run_anew_policy_tp.py"),
            "--policy", backend, "--model", str(model_path),
            "--study", str(STUDY), "--workload", str(workload), "--window", "1800",
            "--out", str(out), "--gpu-uuids", ",".join(gpus), "--tp", str(tp),
            "--artifact", str(ARTIFACT), "--client-python", str(PYTHON),
            "--programs-dir", str(ROOT / "programs"), "--harness-dir", str(ROOT / "harness"),
            "--max-model-len", str(context),
        ]
        if backend == "ours":
            command += ["--kv-knee-cap-ratio", "1.0",
                        "--fit-path", str(STUDY / "assets/OURS1_FIT_MODEL_MIXED_V1.json")]
            if ARMS[arm].get("cost_profile"):
                command += ["--cost-profile", str(ROOT / "calibration/profiles" / f"{args.model}.json")]
            if ARMS[arm].get("idle_rescue"):
                command += ["--idle-rescue", "--rescue-ttl", "60"]
            command += ["--latency-tbt-gate", ARMS[arm].get("latency_tbt_gate", "clock")]
            for option, key in (("expiry-mode", "expiry_mode"), ("planner-ablation", "planner_ablation"),
                                ("native-visibility", "native_visibility"), ("v3", "v3"), ("ablation", "kv")):
                if key in ARMS[arm]:
                    command += [f"--{option}", ARMS[arm][key]]
        elif backend in ("jitserve", "ltr"):
            command += ["--jitserve-assets", "/mnt/nvme1/xty/jitserve_assets"]
        else:
            command = [
                str(PYTHON), "-B", str(ROOT / "harness/vllm_v1/run_sarathi_artifact.py"),
                "--artifact", str(ARTIFACT), "--model", str(model_path),
                "--study", str(STUDY), "--workload", str(workload), "--window", "1800",
                "--out", str(out), "--tp", str(tp), "--max-model-len", str(context),
            ]
            command += ["--baseline-mode", ARMS[arm].get("baseline_mode", "sarathi")]
        if args.model == "Qwen3-30B-A3B":
            command += ["--hf-overlay", "/mnt/nvme1/xty/runs/a800_sarathi_artifact_main_20261212_v1.zOWQHpcv/hf-qwen3-overlay"]
        with (args.out / f"{arm}.out").open("x") as stdout, (args.out / f"{arm}.err").open("x") as stderr:
            subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
        result = json.loads((out / "SINGLE.json").read_text())
        audited_trace(out / "http")
        assert result["gate"] == "PASS" and result["swap_aborts"] == 0
        runtime = result["runtime"]
        assert runtime["gpu_uuids"] == gpus and runtime["tensor_parallel_size"] == tp
        expected_batch_tokens = context if arm == "vllm" else 512
        assert runtime["max_model_len"] == context and runtime["max_num_batched_tokens"] == expected_batch_tokens
        if backend == "jitserve":
            assert result["arm"] == "jitserve"
            assert runtime["scheduler"] == "jitserve.scheduler.slo_scheduler.SLOScheduler"
            assert runtime["use_prediction"] and runtime["use_graph_matching"] and runtime["use_online_refinement"]
            assert runtime["official_training_graphs"] > 0
            assert runtime["predictor"] == "jitserve.request_analyzer.prediction"
            assert runtime["slots"] == 128
        elif backend == "fcfs":
            baseline_mode = ARMS[arm].get("baseline_mode", "sarathi")
            expected_arm = (
                "sarathi-style-jitserve-artifact" if baseline_mode == "sarathi"
                else "vllm-fcfs-artifact"
            )
            assert result["arm"] == expected_arm
            assert runtime["scheduler"] == "vllm.core.scheduler.Scheduler"
            assert runtime["policy"] == "fcfs" and not runtime["prediction"]
            assert runtime["slots"] == 128
            assert runtime["chunked_prefill"] is (baseline_mode == "sarathi")
            assert runtime["baseline_mode"] == baseline_mode
        elif backend in ("ltr", "autellix"):
            assert result["arm"] == backend
            assert runtime["scheduler"] == "vllm.core.scheduler.Scheduler"
            expected_policy = "SJFPolicy" if backend == "ltr" else "LASPolicy"
            assert runtime["policy_class"] == expected_policy
            assert runtime["chunked_prefill"] and runtime["max_num_batched_tokens"] == 512
            if backend == "ltr":
                assert runtime["use_prediction"] and not runtime["use_graph_matching"]
                assert runtime["use_online_refinement"] is False
            else:
                assert not runtime["use_prediction"] and not runtime["use_graph_matching"]
        else:
            assert runtime["backend"] == "jitserve" and runtime["native_stop"]
            assert runtime["slots"] == 128 and runtime["policy_flags"] == ""
            profile = ROOT / "calibration/profiles" / f"{args.model}.json"
            expected_costs = json.loads(profile.read_text())["parameters"] if ARMS[arm].get("cost_profile") else None
            assert runtime["costs"] == expected_costs
            assert runtime["idle_rescue"] is ARMS[arm].get("idle_rescue", False)
            assert runtime["latency_tbt_gate"] is (ARMS[arm].get("latency_tbt_gate", "clock") == "clock")
            assert runtime["expiry_mode"] == ARMS[arm].get("expiry_mode", "both")
            assert runtime["planner_ablation"] == ARMS[arm].get("planner_ablation", "full")
            assert runtime["native_visibility"] == ARMS[arm].get("native_visibility", "planner")
            assert runtime["v3"]["mode"] == ARMS[arm].get("v3", "a")
            assert runtime["ablation"] == ARMS[arm].get("kv", "full")
            assert not runtime["fast_track"]
        assert not result.get("policy_outcomes", {}).get("engine_abort")
        assert (args.out / f"{arm}.err").stat().st_size == 0
        row = dict(model=args.model, rate=args.rate, arm=arm, order=position,
                   path=str(out), **metrics(result))
        rows.append(row)
        dump(args.out / "PAIR_RESULT.json", dict(report, rows=rows))
        print("FORMAL_ARM_PASS", json.dumps(row), flush=True)
    first, second = [args.out / arm / "http" for arm in args.arms]
    pair = compare(first, second)
    audit_artifact()
    with (args.out / "PAIR_RESULT.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in rows[0] if key not in ("outcomes", "gpu_uuids")])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value for key, value in row.items() if key in writer.fieldnames})
    dump(args.out / "audit_pass.json", dict(pair=pair, **report))
    print("FORMAL_PAIR_PASS", args.out, flush=True)


if __name__ == "__main__":
    main()
