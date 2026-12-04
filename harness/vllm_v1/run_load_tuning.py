"""Run a baseline and two sequential keep/revert decisions on the fixed GPU2 trace."""

import argparse
import fcntl
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

from launch_pair import FIT, HERE, REPO, program_hashes, verify_engine_config
from replay_http import dump, need, read_json, sha
from run_ablation_sweep import paired_report


def atomic_dump(path, value):
    temporary = path.with_suffix(".tmp")
    dump(temporary, value)
    temporary.replace(path)


def decision(report):
    base, trial = report["baseline"], report["variant"]
    credit = trial["credit_per_second"] - base["credit_per_second"]
    timely = trial["timely"] - base["timely"]
    return dict(keep=credit > 0 and timely >= 0, delta_credit_s=credit, delta_timely=timely,
                baseline=base, trial=trial)


def validate(out, mode, source, programs, gpu_uuid):
    row, _ = read_json(out / "SINGLE.json")
    config = row["runtime"]
    need(row["gate"] == "PASS" and row["manifest"] == source["manifest"]
         and row["fit_sha256"] == source["fit_sha256"]
         and row["kv_capacity_tokens"] == source["kv_capacity_tokens"],
         f"workload, FIT or native capacity drift: {mode}")
    need(config["program_sha256"] == programs and config["device"] == 2
         and config["device_uuid"] == gpu_uuid and config["tuning"] == mode
         and not config["wide_bank"] and config["proactive_preemption"]
         and config["ablation"] == "full", f"invalid runtime: {mode}")
    baseline_args, args = source["runtime"]["argv"].copy(), config["argv"].copy()
    baseline_args[baseline_args.index("--port") + 1] = "<port>"
    args[args.index("--port") + 1] = "<port>"
    need(args == baseline_args, "vLLM launch arguments drift")
    need(verify_engine_config(out / row["arm"], config, row["fit_sha256"])
         == row["ablation_engine"], f"engine receipt changed: {mode}")
    return out / row["arm"] / "http", row


def run(args):
    need(version("vllm") == "0.34.0", "vLLM must be 0.34.0")
    source, digest = read_json(args.reference / "SINGLE.json")
    manifest = source["manifest"]
    need(source["gate"] == "PASS" and manifest["source_rate"] == .8
         and manifest["window_seconds"] == 1800 and len(manifest["roots"]) == 1440
         and manifest["workload_sha256"] == sha(args.workload.read_bytes())
         and source["fit_sha256"] == sha(FIT.read_bytes()), "not the pinned 0.8 input trace")
    programs = program_hashes(REPO / "programs")
    harness = {p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))}
    plan = dict(reference=str(args.reference), reference_sha256=digest, mode_order=["baseline", "zombie"],
                rule="Keep only if credit/s increases and timely chains do not decrease",
                program_sha256=programs, harness_sha256=harness, gpu_uuid=args.gpu_uuid)
    plan_file = args.out / "PLAN.json"
    if plan_file.exists():
        need(read_json(plan_file)[0] == plan, "tuning plan changed")
    else:
        atomic_dump(plan_file, plan)

    def arm(mode):
        need(program_hashes(REPO / "programs") == programs
             and {p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))} == harness,
             "tuning source changed")
        base = args.out / mode
        complete = sorted(p.parent for p in args.out.glob(f"{mode}.retry-*/SINGLE.json"))
        if (base / "SINGLE.json").is_file():
            complete.append(base)
        need(len(complete) <= 1, f"ambiguous complete attempts for {mode}")
        if complete:
            out = complete[0]
            print(f"RESUME_PASS={mode} PATH={out}", flush=True)
        else:
            out = base
            attempt = 0
            while out.exists():
                attempt += 1
                out = args.out / f"{mode}.retry-{attempt:02d}"
            print(f"START_ARM={mode} PATH={out}", flush=True)
            subprocess.run([
                sys.executable, "-B", str(HERE / "launch_pair.py"), "--gpu", "2", "--gpu-uuid",
                args.gpu_uuid, "--study", str(args.study), "--workload", str(args.workload),
                "--model", str(args.model), "--window", "1800", "--slots", "32",
                "--kv-cache-bytes", "17582522368", "--preemption", "--single-arm",
                "--ablation", "full", "--tuning", mode, "--out", str(out),
            ], check=True)
        http, row = validate(out, mode, source, programs, args.gpu_uuid)
        print(f"DONE_ARM={mode} PATH={out}", flush=True)
        return http, row

    baseline, baseline_row = arm("baseline")
    historical = paired_report(args.reference / source["arm"] / "http", baseline)
    atomic_dump(args.out / "HISTORICAL_SANITY.json", historical)
    zombie, zombie_row = arm("zombie")
    first_pair = paired_report(baseline, zombie)
    atomic_dump(args.out / "DIRECTION1.json", first_pair)
    first = decision(first_pair)
    first.update(baseline_telemetry=baseline_row["tuning_telemetry"],
                 trial_telemetry=zombie_row["tuning_telemetry"])
    winner = "zombie" if first["keep"] else "baseline"
    selected, selected_row = (zombie, zombie_row) if first["keep"] else (baseline, baseline_row)
    decisions = dict(gate="IN_PROGRESS", direction1=first, selected=winner)
    atomic_dump(args.out / "DECISIONS.json", decisions)
    print(f"DIRECTION1_KEEP={first['keep']} SELECTED={winner}", flush=True)
    candidate = "zombie_fast" if first["keep"] else "fast"
    fast, fast_row = arm(candidate)
    second_pair = paired_report(selected, fast)
    atomic_dump(args.out / "DIRECTION2.json", second_pair)
    second = decision(second_pair)
    second.update(baseline_telemetry=selected_row["tuning_telemetry"],
                  trial_telemetry=fast_row["tuning_telemetry"])
    winner = candidate if second["keep"] else winner
    decisions.update(gate="PASS", direction2=second, selected=winner)
    atomic_dump(args.out / "DECISIONS.json", decisions)
    print(f"DIRECTION2_KEEP={second['keep']} FINAL={winner}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "study", "workload", "model", "out"):
        parser.add_argument(f"--{name}", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
