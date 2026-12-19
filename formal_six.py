"""Run the six primary arms sequentially on one immutable Slurm allocation."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from harness.replay_http import audited_trace, load


ROOT = Path(__file__).resolve().parent
ARTIFACT = Path("/mnt/nvme1/xty/jitserve_official_anew")
STUDY = Path("/mnt/nvme1/xty/studies/mixed_llm_v1_20261216")
PYTHON = Path("/mnt/nvme1/xty/venv-vllm032/bin/python")
COMMIT = "ef3ab0c3f3cf42baa6dc3f928bee7675c2efa0c6"
QWEN3_OVERLAY = Path(
    "/mnt/nvme1/xty/runs/a800_sarathi_artifact_main_20261212_v1.zOWQHpcv/hf-qwen3-overlay"
)
MODELS = {
    "llama3.1-8": (1, 8192),
    "Qwen2.5-14B-Instruct": (2, 12288),
    "Qwen2.5-32B-Instruct": (2, 12288),
    "Qwen3-30B-A3B": (2, 12288),
    "Llama-3.1-70B-Instruct": (4, 8192),
}
PRIMARY_ARMS = ("ours", "jitserve", "vllm", "sarathi", "ltr", "autellix")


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
    values = result["metrics"]["all"]
    window = result["manifest"]["window_seconds"]
    weighted = values["weighted_tokens"]
    decode = values["emitted_tokens"]
    return {
        "raw_per_second": (weighted - 7 * decode) / window,
        "weighted_per_second": weighted / window,
        "goodput_per_second": values["credit_per_second"],
        "request_goodput_per_second": values["timely"] / window,
        "leakage": values["leakage"],
        "timely_rate": values["timely_rate"],
        "timely_roots": values["timely"],
        "arrived": values["arrived"],
        "prefill_tokens": weighted - 8 * decode,
        "decode_tokens": decode,
        "outcomes": values["outcomes"],
        "gpu_uuids": result["runtime"]["gpu_uuids"],
    }


def build_command(arm, *, model, rate, out, gpus, tp, context, window, smoke):
    workload = STUDY / f"cases_wf20fixed/mix771_r{rate}p0/WORKLOAD.json"
    model_path = Path("/mnt/nvme1/models") / model
    common = [
        "--artifact", str(ARTIFACT), "--model", str(model_path),
        "--study", str(STUDY), "--workload", str(workload),
        "--window", str(window), "--out", str(out), "--tp", str(tp),
        "--max-model-len", str(context),
    ]
    if smoke:
        common.append("--smoke")
    overlay = ["--hf-overlay", str(QWEN3_OVERLAY)] if model == "Qwen3-30B-A3B" else []
    if arm in ("vllm", "sarathi"):
        mode = "vllm" if arm == "vllm" else "sarathi"
        return [
            str(PYTHON), "-B", str(ROOT / "harness/vllm_v1/run_sarathi_artifact.py"),
            *common, "--baseline-mode", mode, *overlay,
        ]

    backend = "ours" if arm == "ours" else arm
    command = [
        str(PYTHON), "-B", str(ROOT / "harness/vllm_v0_vanilla/run_anew_policy_tp.py"),
        "--policy", backend, "--gpu-uuids", ",".join(gpus),
        "--client-python", str(PYTHON), "--harness-dir", str(ROOT / "harness"),
        "--programs-dir", str(ROOT / "programs"), *common,
    ]
    if backend in ("jitserve", "ltr"):
        command += ["--jitserve-assets", "/mnt/nvme1/xty/jitserve_assets"]
    if backend == "ours":
        command += [
            "--fit-path", str(STUDY / "assets/OURS1_FIT_MODEL_MIXED_V1.json"),
            "--kv-knee-cap-ratio", "1.0", "--latency-tbt-gate", "clock",
            "--policy-flags", "",
        ]
    return [*command, *overlay]


def validate(arm, result, *, model, rate, gpus, tp, context):
    if result.get("gate") != "PASS" or result.get("swap_aborts") != 0:
        raise ValueError(f"{arm} did not pass its engine or swap gate")
    if result.get("policy_outcomes", {}).get("engine_abort"):
        raise ValueError(f"{arm} reported engine aborts")
    if result.get("manifest", {}).get("source_rate") != rate:
        raise ValueError(f"{arm} replayed the wrong arrival rate")
    runtime = result["runtime"]
    if runtime.get("gpu_uuids") != gpus or runtime.get("tensor_parallel_size") != tp:
        raise ValueError(f"{arm} GPU or TP receipt mismatch")
    expected_batch_tokens = context if arm == "vllm" else 512
    if runtime.get("max_model_len") != context or runtime.get("max_num_batched_tokens") != expected_batch_tokens:
        raise ValueError(f"{arm} context or batch-token receipt mismatch")
    if arm == "ours":
        expected = {
            "backend": "jitserve", "native_stop": True, "policy_flags": "",
            "slots": 128, "v3": {"mode": "a", "interval": 64, "threshold": 0.45, "margin": 1.25},
            "ablation": "full", "planner_ablation": "full", "expiry_mode": "both",
            "native_visibility": "planner", "fast_track": False,
            "latency_tbt_gate": True, "idle_rescue": False,
        }
        for key, value in expected.items():
            if runtime.get(key) != value:
                raise ValueError(f"Ours receipt mismatch for {key}: {runtime.get(key)!r}")
        if runtime.get("scheduler") != "ours_jitserve.ArtifactChainScheduler":
            raise ValueError("Ours scheduler receipt mismatch")
    elif arm == "jitserve":
        if result.get("arm") != "jitserve" or runtime.get("scheduler") != "jitserve.scheduler.slo_scheduler.SLOScheduler":
            raise ValueError("JITServe scheduler receipt mismatch")
        if not all(runtime.get(key) for key in ("use_prediction", "use_graph_matching", "use_online_refinement")):
            raise ValueError("official JITServe mechanisms are not active")
    elif arm in ("vllm", "sarathi"):
        expected = "vllm-fcfs-artifact" if arm == "vllm" else "sarathi-style-jitserve-artifact"
        if result.get("arm") != expected or runtime.get("scheduler") != "vllm.core.scheduler.Scheduler":
            raise ValueError(f"{arm} FCFS scheduler receipt mismatch")
        if runtime.get("baseline_mode") != arm or runtime.get("chunked_prefill") is not (arm == "sarathi"):
            raise ValueError(f"{arm} baseline mode receipt mismatch")
    else:
        expected_policy = "SJFPolicy" if arm == "ltr" else "LASPolicy"
        if result.get("arm") != arm or runtime.get("policy_class") != expected_policy:
            raise ValueError(f"{arm} policy receipt mismatch")
        if not runtime.get("chunked_prefill"):
            raise ValueError(f"{arm} must use chunked prefill")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--rate", type=int, choices=(6, 8), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=float, default=1800)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=PRIMARY_ARMS, default=PRIMARY_ARMS)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID", "").isdecimal():
        raise ValueError("six-method runs must run in a Slurm allocation")
    if args.smoke and args.window != 180:
        raise ValueError("smoke runs must use a 180-second window")
    if not args.smoke and args.window != 1800:
        raise ValueError("formal runs must use a 1800-second window")
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False)
    tp, context = MODELS[args.model]
    gpus = subprocess.check_output(["slurm-gpu-uuids"], text=True).strip().split(",")
    if len(gpus) != tp or len(set(gpus)) != tp:
        raise ValueError("Slurm GPU allocation does not match the model")
    subprocess.run(["sha256sum", "--quiet", "-c", "sources.sha256"], cwd=ROOT, check=True)
    audit_artifact()
    source_hash = hashlib.sha256((ROOT / "sources.sha256").read_bytes()).hexdigest()
    report = {
        "schema": 1, "model": args.model, "rate": args.rate, "tp": tp,
        "context": context, "window": args.window, "smoke": args.smoke,
        "source_hash": source_hash, "artifact_commit": COMMIT,
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "arms": list(args.arms),
        "gpu_uuids": gpus,
    }
    dump(args.out / "SIX_CONFIG.json", report)
    rows, manifest = [], None
    for position, arm in enumerate(args.arms):
        arm_out = args.out / arm
        command = build_command(
            arm, model=args.model, rate=args.rate, out=arm_out, gpus=gpus,
            tp=tp, context=context, window=args.window, smoke=args.smoke,
        )
        with (args.out / f"{arm}.out").open("x") as stdout, (args.out / f"{arm}.err").open("x") as stderr:
            subprocess.run(command, stdout=stdout, stderr=stderr, check=True)
        result = json.loads((arm_out / "SINGLE.json").read_text())
        audited_trace(arm_out / "http")
        validate(arm, result, model=args.model, rate=args.rate, gpus=gpus, tp=tp, context=context)
        current_manifest = result["manifest"]
        if manifest is None:
            manifest = current_manifest
        elif current_manifest != manifest:
            raise ValueError(f"{arm} used a different frozen workload manifest")
        if (args.out / f"{arm}.err").stat().st_size:
            raise ValueError(f"{arm} emitted stderr")
        row = dict(model=args.model, rate=args.rate, arm=arm, order=position,
                   path=str(arm_out), **metrics(result))
        rows.append(row)
        dump(args.out / "SIX_RESULT.json", dict(report, manifest=manifest, rows=rows))
        print("SIX_ARM_PASS", json.dumps(row), flush=True)

    dump(args.out / "audit_pass.json", dict(report, manifest=manifest, rows=rows, gate="PASS"))
    with (args.out / "SIX_RESULT.csv").open("x", newline="") as stream:
        fields = [key for key in rows[0] if key not in ("outcomes", "gpu_uuids")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    print("SIX_METHOD_PASS", args.out, flush=True)


if __name__ == "__main__":
    main()
