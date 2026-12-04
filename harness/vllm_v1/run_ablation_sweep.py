"""Queue a one-component-at-a-time sweep after the existing three-rate run."""

import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from first_stage import WIDE_ROOTS, observations, report_group
from launch_pair import FIT, HERE, REPO, program_hashes, verify_engine_config
from replay_http import compare, dump, need, read_json

sys.path.insert(0, str(REPO / "programs"))
from ours1.v1_policy import ABLATIONS


# Fixed ahead of measurement. Alternate forecasting and execution components.
ORDER = (
    "full", "no_future_critical", "no_preemption", "no_fast_track", "unit_reward",
    "no_cohort_packing", "no_handoff", "no_future_work", "no_kv_lookahead",
    "no_successor_boost", "no_standby_refill", "fixed_decode", "no_standby_floor",
    "no_plan_cooldown",
)


def wait_for_primary(root, session):
    while True:
        log = (root / "sweep.log").read_text()
        exits = [line for line in log.splitlines() if line.startswith("SWEEP_EXIT=")]
        if exits:
            need(exits == ["SWEEP_EXIT=0"], f"main sweep did not pass: {exits}")
            break
        live = subprocess.run(["tmux", "has-session", "-t", f"={session}"],
                              stderr=subprocess.DEVNULL, check=False)
        if live.returncode != 0:
            # Close the race with the exit trap publishing the final marker.
            need("SWEEP_EXIT=0" in (root / "sweep.log").read_text().splitlines(),
                 "main sweep session ended without a successful exit receipt")
            break
        time.sleep(15)
    refs = {}
    for rate, name, roots in ((0.4, "r0p4", 720), (0.6, "r0p6", 1080), (0.8, "r0p8", 1440)):
        path = root / name
        row, _ = read_json(path / "SINGLE.json")
        manifest = row["manifest"]
        need(row["gate"] == "PASS" and row["runtime"]["wide_bank"] is False
             and row["runtime"]["proactive_preemption"] is True
             and manifest["source_rate"] == rate and manifest["window_seconds"] == 1800
             and len(manifest["roots"]) == roots, f"invalid main sweep receipt: {name}")
        refs[name] = row
    return refs["r0p6"]


def validate(row, plan, arm, main):
    config = row["runtime"]
    need(row["gate"] == "PASS" and row["arm"] == "ours1" and config["ablation"] == arm,
         f"missing audited ablation: {arm}")
    need(row["manifest"] == main["manifest"] and row["fit_sha256"] == main["fit_sha256"]
         and row["kv_capacity_tokens"] == main["kv_capacity_tokens"], f"replay inputs drift: {arm}")
    need(config["program_sha256"] == plan["program_sha256"] and config["device"] == plan["gpu"]
         and config["device_uuid"] == plan["gpu_uuid"] and not config["wide_bank"]
         and config["proactive_preemption"] == (arm != "no_preemption"), f"runtime drift: {arm}")
    # Compare executable and all flags, allowing only the fresh loopback port.
    def argv(config):
        args = config["argv"].copy()
        args[args.index("--port") + 1] = "<port>"
        return args

    need(argv(config) == argv(main["runtime"]), f"vLLM args drift: {arm}")


def paired_report(reference, candidate):
    result = compare(reference, candidate)
    result["baseline"] = result.pop("native")
    result["variant"] = result.pop("ours1")
    for row in result["by_group"].values():
        for metric in ("timely", "credit"):
            row[f"baseline_{metric}"] = row.pop(f"native_{metric}")
            row[f"variant_{metric}"] = row.pop(f"ours1_{metric}")
    raws = [(read_json(arm / "ROOTS.json")[0], read_json(arm / "START.json")[0])
            for arm in (reference, candidate)]
    result["first_stage"] = {}
    for shape in (*WIDE_ROOTS, None):
        label = ",".join(map(str, shape)) if shape else "width_1_roots"
        before, after = (observations(*raw, shape) for raw in raws)
        if before or after:
            result["first_stage"][label] = report_group(before, after)
    return result


def hashes(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "study", "workload", "model", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--primary-session", required=True)
    ap.add_argument("--gpu-uuid", required=True)
    args = ap.parse_args()
    need(set(ORDER) == {*ABLATIONS, "full"} and len(ORDER) == len(ABLATIONS) + 1,
         "incomplete or duplicate ablation order")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    from importlib.metadata import version

    need(version("vllm") == "0.34.0", "wrong vLLM version")
    plan = dict(
        order=list(ORDER), components=ABLATIONS, primary=str(args.primary.resolve()),
        gpu=2, gpu_uuid=args.gpu_uuid, rate=0.6, window_seconds=1800, slots=32,
        kv_cache_bytes=17582522368, vllm_version="0.34.0", wide_bank=False,
        program_sha256=program_hashes(REPO / "programs"),
        input_sha256=hashes([FIT, args.workload, *sorted(HERE.glob("*.py"))]),
    )
    plan_file = args.out / "PLAN.json"
    if plan_file.exists():
        need(read_json(plan_file)[0] == plan, "queue inputs changed on resume")
    else:
        dump(plan_file, plan)
    print(f"WAIT_PRIMARY={args.primary} ARMS={len(ORDER)}", flush=True)
    reference = wait_for_primary(args.primary, args.primary_session)
    print("PRIMARY_PASS; GPU2 sweep is eligible to start", flush=True)
    command = [
        sys.executable, "-B", str(HERE / "launch_pair.py"), "--gpu", "2", "--gpu-uuid", args.gpu_uuid,
        "--study", str(args.study), "--workload", str(args.workload), "--model", str(args.model),
        "--window", "1800", "--slots", "32", "--kv-cache-bytes", "17582522368",
        "--preemption", "--single-arm",
    ]
    control = None
    results = {}
    for mode in ORDER:
        need(program_hashes(REPO / "programs") == plan["program_sha256"] and
             hashes(map(Path, plan["input_sha256"])) == plan["input_sha256"],
             "snapshot changed during sweep")
        original = args.out / mode
        passed = sorted(
            path.parent for path in args.out.glob(f"{mode}.retry-*/SINGLE.json")
        )
        if (original / "SINGLE.json").is_file():
            passed.append(original)
        need(len(passed) <= 1, f"ambiguous completed attempts for {mode}")
        if passed:
            out = passed[0]
            print(f"RESUME_PASS={mode} PATH={out}", flush=True)
        else:
            out = original
            attempt = 0
            while out.exists():
                attempt += 1
                out = args.out / f"{mode}.retry-{attempt:02d}"
            print(f"START_ARM={mode} PATH={out}", flush=True)
            subprocess.run([*command, "--ablation", mode, "--out", str(out)], check=True)
        receipt, _ = read_json(out / "SINGLE.json")
        validate(receipt, plan, mode, reference)
        need(verify_engine_config(out / "ours1", receipt["runtime"], receipt["fit_sha256"])
             == receipt["ablation_engine"], f"engine receipt changed: {mode}")
        http = out / "ours1" / "http"
        if mode == "full":
            prior = args.primary / "r0p6" / reference["arm"] / "http"
            dump(out / "ORIGINAL_SANITY.json", paired_report(prior, http))
            control = http
            delta = {}
        else:
            pair = paired_report(control, http)
            dump(out / "ABLATION.json", pair)
            base, variant = pair["baseline"], pair["variant"]
            delta = dict(
                credit_per_second=variant["credit_per_second"] - base["credit_per_second"],
                timely_pp=(variant["timely_rate"] - base["timely_rate"]) * 100,
            )
        results[mode] = dict(path=str(out), totals=receipt["metrics"]["all"], vs_full=delta)
        dump(args.out / "PROGRESS.json", results)
        print(f"DONE_ARM={mode}", flush=True)
    dump(args.out / "SWEEP.json", dict(gate="PASS", results=results, plan=plan))
    print("ABLATION_SWEEP_PASS", flush=True)


if __name__ == "__main__":
    main()
