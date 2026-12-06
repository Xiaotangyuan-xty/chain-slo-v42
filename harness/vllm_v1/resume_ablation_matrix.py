"""Finish the prescribed OursNew ablation matrix across three exclusive GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

from launch_pair import FIT, HERE, REPO, kv_capacity, nv, pids, program_hashes, slot_steps
from launch_pair import tuning_telemetry, verify_engine_config
from replay_http import audited_trace, load, need, read_json, sha
from run_ablation_sweep import paired_report
from run_gpu1_ablations import ORDER, OURS, KV_BYTES, arm_settings, atomic_dump, attempt, result_delta


UUIDS = {
    0: "GPU-ff8c7d5c-f75c-26e1-43de-b40ca283f938",
    1: "GPU-f5874940-7f3b-ad3e-b810-bc7dda423d1a",
    2: "GPU-e085e0e1-a283-82f2-325b-01981b51f984",
}
HISTORICAL = ORDER[:7]
SHARDS = {
    0: ("no_full_batch_fast", "no_future_work", "no_standby_refill"),
    1: ("no_handoff", "no_kv_lookahead", "no_standby_floor"),
    2: ("no_successor_boost", "fixed_decode", "no_plan_cooldown"),
}


def stable_args(config):
    args = config["argv"].copy()
    args[args.index("--port") + 1] = "<port>"
    return args


def validate(row, work, mode, gpu, plan):
    config = row["runtime"]
    ablation, tuning = arm_settings(mode)
    need(row["gate"] == "PASS" and row["arm"] == "ours1"
         and row["manifest"] == plan["manifest"]
         and row["fit_sha256"] == plan["fit_sha256"] and row["kv_capacity_tokens"] == 134144,
         f"manifest, FIT or KV capacity mismatch: {mode}")
    need(config["device"] == gpu and config["device_uuid"] == UUIDS[gpu]
         and config["program_sha256"] == plan["program_sha256"]
         and not config["wide_bank"] and config["ablation"] == ablation and config["tuning"] == tuning
         and config["proactive_preemption"] == (ablation != "no_preemption")
         and stable_args(config) == plan["normalized_vllm_argv"], f"engine settings mismatch: {mode}")
    need(verify_engine_config(work, config, plan["fit_sha256"]) == row["ablation_engine"],
         f"engine receipt changed: {mode}")
    if ablation == "no_preemption":
        need(not row["tuning_telemetry"]["counters"].get("proactive_preempted_requests"),
             "active preemption occurred with policy disabled")
    audited, _, _ = audited_trace(work / "http")
    need(audited["metrics"] == row["metrics"], f"raw score differs from receipt: {mode}")


def recover_cohort(args, plan):
    mode = "no_cohort_packing"
    work = args.previous / mode / "ours1"
    log = args.previous.parent / "resume.log"
    after = log.read_text().split("START_ARM=no_cohort_packing ", 1)[1]
    need("ENGINE_CONFIG_PASS=no_cohort_packing" in after and "in launch_with_ipc\n    idle(args)" in after
         and "QUEUE_EXIT=1" in after, "only the previously observed post-replay cleanup failure is recoverable")
    trace, attempted, finished = audited_trace(work / "http")
    config, _ = read_json(work / "SERVER_CONFIG.json")
    start, _ = read_json(work / "http/START.json")
    with (work / "gpu-samples.jsonl").open() as stream:
        received = [json.loads(line) for line in stream]
    stamps = [row["time"] for row in received if start["origin"] <= row["time"] < start["cutoff"]]
    gaps = ([stamps[0] - start["origin"], start["cutoff"] - stamps[-1]]
            + [b - a for a, b in zip(stamps, stamps[1:])]) if stamps else []
    need(gaps and min(gaps) >= 0 and max(gaps) <= 6, "ownership sampling does not cover the replay")
    final_client = json.loads((work / "client.log").read_text().splitlines()[-1])
    need(final_client == trace["metrics"]["all"], "the old client did not publish the audited totals")
    server_tail = (work / "server.log").read_text()
    need("Application shutdown complete." in server_tail, "no original shutdown receipt")
    slots = slot_steps(work)
    need(slots["bank_model_steps"] == 0, "wide bank unexpectedly active")
    trace.update(
        arm="ours1", runtime=config, kv_capacity_tokens=kv_capacity(work), fit_sha256=plan["fit_sha256"],
        attempted_inputs=len(attempted), finished_prompt_receipts=len(finished), wide_bank_slot_steps=slots,
        ablation_engine=verify_engine_config(work, config, plan["fit_sha256"]),
        tuning_telemetry=tuning_telemetry(work, config, require_saturation=False),
        recovery=dict(type="post-window CPU/GPU cleanup audit", original=str(work),
                      ownership_samples=len(stamps), max_ownership_sample_gap_s=max(gaps),
                      old_final_receipt_missing=True,
                      evidence_sha256={str(p): sha(p.read_bytes()) for p in (
                          log, work/"gpu-samples.jsonl", work/"client.log", work/"server.log",
                          work/"tuning.jsonl", work/"slot-steps.log")}),
    )
    validate(trace, work, mode, 1, plan)
    atomic_dump(args.out / "RECOVERED_NO_COHORT_PACKING.json", trace)
    return trace


def wait_idle(gpu, out):
    notified = False
    with open(f"/tmp/xuetianyou_ours1_a40_gpu{gpu}.lock", "a") as lock:
        while True:
            need(not (out / "HOLD.json").exists(), "matrix held by operator")
            uuid, memory = (s.strip() for s in nv(gpu, "--query-gpu=uuid,memory.used").split(","))
            need(uuid == UUIDS[gpu], f"GPU{gpu} UUID changed")
            if int(memory) == 0 and not pids(gpu):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    return
            if not notified:
                print(f"WAIT_GPU_IDLE={gpu}; no external process signaled", flush=True)
                notified = True
            time.sleep(15)


def compare_arm(out, mode, row, before, after):
    ref_open = paired_report(before, out)
    ref_close = paired_report(after, out)
    return dict(metrics=row["metrics"]["all"], telemetry=row["tuning_telemetry"],
                vs_open=result_delta(ref_open), vs_close=result_delta(ref_close),
                pairs=dict(open=ref_open, close=ref_close))


def wait_previous_shard(args, gpu):
    """Adopt a failed shard only once its original worker can no longer launch."""
    if not args.adopt_session:
        return
    log = args.out.parent / "queue.log"
    prefix = f"SHARD_ERROR={gpu}:"
    announced = False
    while True:
        need(not (args.out / "HOLD.json").exists(), "matrix held by operator")
        markers = log.read_text().splitlines()
        if any(line.startswith(prefix) for line in markers):
            return
        active = subprocess.run(["tmux", "has-session", "-t", f"={args.adopt_session}"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if active.returncode != 0:
            need(any(line.startswith("QUEUE_EXIT=") for line in log.read_text().splitlines()),
                 "original matrix session disappeared without a terminal receipt")
            return
        if not announced:
            print(f"WAIT_PREVIOUS_SHARD={gpu}; existing arm and controller untouched", flush=True)
            announced = True
        time.sleep(15)


def foreign_interruption(out, message):
    """Retry only arms demonstrably interrupted by foreign GPU compute."""
    path = out / "ours1/GPU_RELEASE.json"
    if not path.is_file() or "GPU compute processes are not exclusively from this server" not in message:
        return False
    row, _ = read_json(path)
    return row["owned_compute_released"] is True and bool(row["foreign_compute_pids"])


def run_shard(args, plan, gpu):
    wait_previous_shard(args, gpu)
    shard = args.out / f"gpu{gpu}"
    shard.mkdir(exist_ok=True)
    rows, paths = {}, {}
    base = [
        sys.executable, "-B", str(HERE / "launch_pair.py"), "--gpu", str(gpu),
        "--gpu-uuid", UUIDS[gpu], "--study", str(args.study), "--workload", str(args.workload),
        "--model", str(args.model), "--window", "1800", "--slots", "32",
        "--kv-cache-bytes", str(KV_BYTES), "--single-arm", "--preemption",
        "--engine-default-execution", "--ablation-matrix",
    ]
    with (shard / "queue.log").open("a", buffering=1) as log:
        for mode in ("full_open", *SHARDS[gpu], "full_close"):
            need(program_hashes(REPO / "programs") == plan["program_sha256"]
                 and sha(FIT.read_bytes()) == plan["fit_sha256"], "pinned model policy changed")
            for retry in range(6):
                out, reused = attempt(shard, mode)
                if reused:
                    break
                wait_idle(gpu, args.out)
                print(f"START_GPU_ARM={gpu}:{mode} PATH={out}", flush=True)
                ablation, tuning = arm_settings(mode)
                # Per-attempt logs prevent a past error from authorizing a retry.
                isolated = shard / f"{out.name}.launcher.log"
                with isolated.open("w") as attempt_log:
                    status = subprocess.run([
                        *base, "--ablation", ablation, "--tuning", tuning, "--out", str(out)
                    ], stdout=attempt_log, stderr=subprocess.STDOUT)
                message = isolated.read_text()
                print(message, file=log, end="", flush=True)
                if status.returncode == 0:
                    break
                before_start = (not (out / "ours1" / "SERVER_CONFIG.json").exists()
                                and any(x in message for x in ("not idle", "BlockingIOError")))
                interrupted = foreign_interruption(out, message)
                need((before_start or interrupted) and retry < 5,
                     f"GPU{gpu}:{mode} launcher stopped; inspect {shard / 'queue.log'}")
                cause = "foreign compute confirmed" if interrupted else "preflight GPU/lock conflict"
                print(f"RETRY_GPU_ARM={gpu}:{mode} {cause}; preserving {out}", flush=True)
                time.sleep(2)
            row, _ = read_json(out / "SINGLE.json")
            work = out / "ours1"
            validate(row, work, mode, gpu, plan)
            paths[mode] = work / "http"
            rows[mode] = row
            atomic_dump(shard / "PROGRESS.json", {
                k: dict(metrics=v["metrics"]["all"], http=str(paths[k])) for k, v in rows.items()
            })
            print(f"DONE_GPU_ARM={gpu}:{mode}", row["metrics"]["all"], flush=True)
    results = {}
    for mode in SHARDS[gpu]:
        report = compare_arm(paths[mode], mode, rows[mode], paths["full_open"], paths["full_close"])
        report.update(gpu=gpu, http=str(paths[mode]))
        results[mode] = report
        atomic_dump(paths[mode].parents[1] / "ABLATION.json", report)
    close_delta = result_delta(paired_report(paths["full_open"], paths["full_close"]))
    return results, dict(open=str(paths["full_open"]), close=str(paths["full_close"]), close_delta=close_delta)


def run(args):
    need(version("vllm") == "0.34.0", "wrong replay runtime")
    _, _, manifest = load(args.study, args.workload, 1800, False)
    old, digest = read_json(args.previous / "PLAN.json")
    root = args.previous / "full_open" / "SINGLE.json"
    control, _ = read_json(root)
    pending = [mode for modes in SHARDS.values() for mode in modes]
    need(len(pending) == len(set(pending)) == 9 and set(pending) == set(ORDER[7:-1]), "matrix assignment drift")
    need(manifest == old["manifest"] and manifest["source_rate"] == .6
         and old["commit"] == OURS and old["engine_default_execution"]
         and program_hashes(REPO / "programs") == old["program_sha256"]
         and sha(FIT.read_bytes()) == old["fit_sha256"], "source or replay differs from the original sweep")
    plan = dict(
        commit=OURS, manifest=manifest, fit_sha256=old["fit_sha256"], program_sha256=old["program_sha256"],
        previous_plan_sha256=digest, previous=str(args.previous), slots=32, kv_bytes=KV_BYTES,
        normalized_vllm_argv=stable_args(control["runtime"]), order={str(k): list(v) for k, v in SHARDS.items()},
        gpu_uuids={str(k): v for k, v in UUIDS.items()},
        source_sha256={p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
    )
    plan_file = args.out / "PLAN.json"
    if plan_file.is_file():
        previous, plan_digest = read_json(plan_file)
        if previous != plan and args.adopt_session:
            name = Path(__file__).name

            def pinned(value):
                return dict(value, source_sha256={
                    k: v for k, v in value["source_sha256"].items() if k != name
                })

            need(pinned(previous) == pinned(plan), "non-controller trial inputs changed on recovery")
            atomic_dump(args.out / "RECOVERY_PLAN.json", dict(
                original_plan_sha256=plan_digest, previous_session=args.adopt_session,
                controller_before=previous["source_sha256"][name], controller_after=plan["source_sha256"][name],
            ))
        else:
            need(previous == plan, "matrix plan changed on resume")
    else:
        atomic_dump(plan_file, plan)
    historical = {}
    for mode in HISTORICAL:
        work = args.previous / mode / "ours1"
        if mode == "no_cohort_packing":
            row = recover_cohort(args, plan)
        else:
            row, _ = read_json(work.parent / "SINGLE.json")
            validate(row, work, mode, 1, plan)
        historical[mode] = (row, work / "http")
        print(f"REUSED_TRACE={mode}", row["metrics"]["all"], flush=True)
    controls, results, failures = {}, {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(run_shard, args, plan, gpu): gpu for gpu in SHARDS}
        for future in as_completed(jobs):
            gpu = jobs[future]
            try:
                values, controls[str(gpu)] = future.result()
                results.update(values)
            except Exception as error:
                failures[str(gpu)] = repr(error)
                print(f"SHARD_ERROR={gpu}: {error}", flush=True)
            name = "MATRIX_RECOVERY_PROGRESS.json" if args.adopt_session else "MATRIX_PROGRESS.json"
            atomic_dump(args.out / name, dict(controls=controls, failures=failures))
    need(not failures, f"one or more GPU shards failed: {failures}")
    old_control = historical["full_open"][1]
    gpu1_close = Path(controls["1"]["close"])
    for mode, (row, http) in historical.items():
        if mode == "full_open":
            continue
        report = compare_arm(http, mode, row, old_control, gpu1_close)
        report.update(gpu=1, http=str(http), recovered="recovery" in row, historical=True)
        results[mode] = report
    need(set(results) == set(ORDER[1:-1]), "incomplete final ablation set")
    atomic_dump(args.out / "SWEEP.json", dict(gate="PASS", plan=plan, controls=controls,
                                           initial_gpu1_control=str(old_control), results=results))
    print("ABLATION_MATRIX_PASS", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "workload", "model", "out", "previous"):
        p.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    p.add_argument("--adopt-session", help="recover exited shards while the original session finishes")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lock_name = "recovery-queue.lock" if args.adopt_session else "queue.lock"
    with (args.out / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
