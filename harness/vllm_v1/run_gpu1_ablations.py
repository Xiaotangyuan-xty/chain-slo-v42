"""Run the 15 OursNew ablations between two matched GPU1 controls."""

import argparse
import fcntl
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import time

from launch_pair import FIT, HERE, REPO, idle, nv, program_hashes, verify_engine_config
from replay_http import audited_trace, dump, load, need, read_json, sha
from run_ablation_sweep import ABLATIONS, paired_report


GPU_UUID = "GPU-f5874940-7f3b-ad3e-b810-bc7dda423d1a"
KV_BYTES = 17582522368
OURS = "d145dff1e5eb822dd1e364096707bc5ea3971e46"
ORDER = (
    "full_open", "no_zombie_only", "no_future_critical", "no_preemption", "no_fast_track",
    "unit_reward", "no_cohort_packing", "no_full_batch_fast", "no_handoff", "no_future_work",
    "no_kv_lookahead", "no_successor_boost", "no_standby_refill", "fixed_decode",
    "no_standby_floor", "no_plan_cooldown", "full_close",
)


def arm_settings(mode):
    if mode == "no_zombie_only":
        return "full", "fast"
    if mode == "no_full_batch_fast":
        return "full", "zombie"
    return ("full" if mode in ("full_open", "full_close") else mode), "zombie_fast"


def atomic_dump(path, value):
    temporary = path.with_suffix(".tmp")
    dump(temporary, value)
    temporary.replace(path)


def wait_idle(args, timeout=20):
    """Allow a recent utilization sample to expire, never ignore another job."""
    deadline = time.monotonic() + timeout
    while True:
        # UUID, memory and compute PIDs must all pass on every sample.
        idle(args)
        if nv(args.gpu, "--query-gpu=utilization.gpu") == "0":
            return
        need(time.monotonic() < deadline, "GPU1 utilization did not settle after memory was released")
        time.sleep(1)


def bind_plan(out, plan, *, resume_controller_only):
    path = out / "PLAN.json"
    if not path.is_file():
        atomic_dump(path, plan)
        return
    old, digest = read_json(path)
    if old == plan:
        return
    this = Path(__file__).name

    def without_controller_hash(value):
        sources = {k: v for k, v in value["harness_sha256"].items() if k != this}
        return dict(value, harness_sha256=sources)

    need(resume_controller_only and without_controller_hash(old) == without_controller_hash(plan),
         "plan mismatch; keep old receipts separate")
    receipt = dict(original_plan_sha256=digest, previous=old["harness_sha256"][this],
                   controller=plan["harness_sha256"][this],
                   change="controller-only; wait for stale GPU utilization without relaxing ownership")
    history = out / f"RESUME_CONTROLLER_{receipt['controller'][:12]}.json"
    if history.is_file():
        need(read_json(history)[0] == receipt, "resume controller receipt changed")
    else:
        atomic_dump(history, receipt)


def validate(path, mode, manifest, plan):
    row, _ = read_json(path / "SINGLE.json")
    config = row["runtime"]
    ablation, tuning = arm_settings(mode)
    need(row["gate"] == "PASS" and row["arm"] == "ours1" and row["manifest"] == manifest
         and row["fit_sha256"] == plan["fit_sha256"] and row["kv_capacity_tokens"] == 134144,
         f"workload, FIT, or KV capacity changed: {mode}")
    need(config["device"] == 1 and config["device_uuid"] == GPU_UUID
         and config["program_sha256"] == plan["program_sha256"]
         and config["ablation"] == ablation and config["tuning"] == tuning
         and config["proactive_preemption"] == (ablation != "no_preemption")
         and not config["wide_bank"], f"invalid setting receipt: {mode}")
    work = path / "ours1"
    need(verify_engine_config(work, config, row["fit_sha256"]) == row["ablation_engine"],
         f"engine receipt changed: {mode}")
    if ablation == "no_preemption":
        need(not row["tuning_telemetry"]["counters"].get("proactive_preempted_requests"),
             "active displacement ran after it was disabled")
    return row


def comparable_args(row):
    argv = row["runtime"]["argv"].copy()
    argv[argv.index("--port") + 1] = "<loopback port>"
    return argv


def result_delta(pair):
    ref, arm = pair["baseline"], pair["variant"]
    return {"credit_per_second": arm["credit_per_second"] - ref["credit_per_second"],
            "timely": arm["timely"] - ref["timely"]}


def attempt(group, mode):
    default = group / mode
    passes = sorted(p.parent for p in group.glob(f"{mode}.retry-*/SINGLE.json"))
    if (default / "SINGLE.json").exists():
        passes.append(default)
    need(len(passes) <= 1, f"ambiguous passing attempts: {mode}")
    if passes:
        return passes[0], True
    fresh, i = default, 0
    while fresh.exists():
        i += 1
        fresh = group / f"{mode}.retry-{i:02d}"
    return fresh, False


def run(args):
    need(version("vllm") == "0.34.0", "incorrect runtime version")
    need(len(ORDER) == 17 and len(set(ORDER)) == 17
         and set(ORDER[1:-1]) == {*ABLATIONS, "no_zombie_only", "no_full_batch_fast"},
         "incomplete GPU1 ablation matrix")
    _, _, manifest = load(args.study, args.workload, 1800, False)
    need(manifest["source_rate"] == .6 and len(manifest["roots"]) == 1080, "not the fixed 0.6 workload")
    sources = {p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))}
    plan = dict(
        commit=OURS, gpu=1, gpu_uuid=GPU_UUID, version="0.34.0", manifest=manifest,
        slots=32, kv_cache_bytes=KV_BYTES, wide_bank=False,
        engine_default_execution=not args.eager, order=list(ORDER),
        settings={mode: list(arm_settings(mode)) for mode in ORDER},
        fit_sha256=sha(FIT.read_bytes()), program_sha256=program_hashes(REPO / "programs"),
        harness_sha256=sources,
    )
    bind_plan(args.out, plan, resume_controller_only=args.resume_controller_only)
    results, paths, control = {}, {}, None
    base = [
        sys.executable, "-B", str(HERE / "launch_pair.py"), "--gpu", "1", "--gpu-uuid", GPU_UUID,
        "--study", str(args.study), "--workload", str(args.workload), "--model", str(args.model),
        "--window", "1800", "--slots", "32", "--kv-cache-bytes", str(KV_BYTES),
        "--single-arm", "--preemption",
    ]
    if not args.eager:
        base.append("--engine-default-execution")
    for mode in ORDER:
        need(program_hashes(REPO / "programs") == plan["program_sha256"]
             and {p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))} == sources,
             "pinned run sources changed")
        need(not (args.out / "HOLD.json").exists(), "queue paused before the next arm")
        out, reused = attempt(args.out, mode)
        if not reused:
            wait_idle(args)
            print(f"START_ARM={mode} PATH={out}", flush=True)
            ablation, tuning = arm_settings(mode)
            subprocess.run([*base, "--ablation", ablation, "--tuning", tuning, "--out", str(out)],
                           check=True)
        row = validate(out, mode, manifest, plan)
        paths[mode] = out / "ours1/http"
        if reused:
            trace, _, _ = audited_trace(paths[mode])
            need(trace["manifest"] == row["manifest"] and trace["metrics"] == row["metrics"],
                 f"reused score receipt disagrees with raw trace: {mode}")
            print(f"REUSED_PASS={mode} PATH={out}", flush=True)
        result = dict(path=str(out), totals=row["metrics"]["all"], telemetry=row["tuning_telemetry"])
        if control is None:
            control = row
        else:
            need(comparable_args(row) == comparable_args(control), "engine flags drift across arms")
            pair = paired_report(paths["full_open"], paths[mode])
            atomic_dump(out / "VS_FULL_OPEN.json", pair)
            result["vs_full_open"] = result_delta(pair)
        results[mode] = result
        atomic_dump(args.out / "PROGRESS.json", results)
        print(f"DONE_ARM={mode} {result['totals']}", flush=True)
    for mode in ORDER[1:-1]:
        pair = paired_report(paths["full_close"], paths[mode])
        atomic_dump(Path(results[mode]["path"]) / "VS_FULL_CLOSE.json", pair)
        results[mode]["vs_full_close"] = result_delta(pair)
    atomic_dump(args.out / "SWEEP.json", dict(gate="PASS", plan=plan, results=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "workload", "model", "out"):
        p.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    p.add_argument("--eager", action="store_true", help="explicitly use the validated eager profile")
    p.add_argument("--resume-controller-only", action="store_true",
                   help="retain the original plan and allow only a change to this queue controller")
    args = p.parse_args()
    args.gpu, args.gpu_uuid = 1, GPU_UUID
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
