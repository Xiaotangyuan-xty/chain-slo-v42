"""Run exact d145dff with 128 slots and native automatic KV on GPU2."""

import argparse
import fcntl
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import time

from launch_pair import FIT, HERE, REPO, nv, pids, program_hashes, verify_engine_config
from replay_http import dump, load, need, read_json, sha
from run_ablation_sweep import paired_report


GPU_UUID = "GPU-e085e0e1-a283-82f2-325b-01981b51f984"
OURS = "d145dff1e5eb822dd1e364096707bc5ea3971e46"
CASES = (("r0p4", "r0p4_g1_A", .4, 720),
         ("r0p6", "r0p6_g2_A", .6, 1080),
         ("r0p8", "r0p8_g3_A", .8, 1440))


def write(path, data):
    temp = path.with_suffix(".tmp")
    dump(temp, data)
    temp.replace(path)


def wait_gpu(out):
    announced = False
    with open("/tmp/xuetianyou_ours1_a40_gpu2.lock", "a") as lock:
        while True:
            need(not (out / "HOLD.json").exists(), "queue paused by operator")
            uuid, memory = (s.strip() for s in nv(2, "--query-gpu=uuid,memory.used").split(","))
            need(uuid == GPU_UUID, "GPU2 UUID does not match the experiment plan")
            if not int(memory) and not pids(2):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    return
            if not announced:
                print("WAIT_GPU2_IDLE; no other process signaled", flush=True)
                announced = True
            time.sleep(15)


def next_attempt(out, name):
    first = out / name
    passed = [p for p in (first, *out.glob(f"{name}.retry-*")) if (p / "SINGLE.json").is_file()]
    need(len(passed) <= 1, f"multiple matching audit receipts for {name}")
    if passed:
        return passed[0], True
    n, path = 0, first
    while path.exists() or (out / f"{path.name}.launcher.log").exists():
        n += 1
        path = out / f"{name}.retry-{n:02d}"
    return path, False


def retryable(path, error):
    work = path / "ours1"
    if not (work / "SERVER_CONFIG.json").is_file():
        return "not idle" in error or "BlockingIOError" in error
    release = work / "GPU_RELEASE.json"
    if release.is_file() and "GPU compute processes are not exclusively from this server" in error:
        row, _ = read_json(release)
        return row["owned_compute_released"] and bool(row["foreign_compute_pids"])
    return False


def run(args):
    need(version("vllm") == "0.34.0", "wrong runtime")
    reference, ref_sha = read_json(args.reference / "OFFICIAL_PAIR_SWEEP.json")
    need(reference["gate"] == "PASS" and reference["plan"]["ours_commit"] == OURS,
         "not the audited d145dff three-rate reference")
    source = program_hashes(REPO / "programs")
    need(source == reference["plan"]["ours_program_sha256"], "pinned scheduler source differs")
    fit_sha256 = sha(FIT.read_bytes())
    need(fit_sha256 == reference["plan"]["fit_sha256"], "FIT differs from the earlier experiment")
    plan = dict(
        commit=OURS, gpu=2, gpu_uuid=GPU_UUID, model=str(args.model), vllm="0.34.0",
        slots=128, max_batched_tokens=2048, kv_sizing="native_auto", device_memory_fraction=None,
        window_seconds=1800, preemption=True, wide_bank=False, engine_default_execution=True,
        reference=str(args.reference), reference_sha256=ref_sha,
        program_sha256=source, fit_sha256=fit_sha256,
        workload_sha256={name: sha((args.study / "cases" / spec / "WORKLOAD.json").read_bytes())
                         for name, spec, *_ in CASES},
        harness_sha256={name: sha((HERE / name).read_bytes()) for name in (
            "run_gpu2_autokv.py", "launch_pair.py", "replay_http.py", "run_ablation_sweep.py")},
    )
    p = args.out / "PLAN.json"
    if p.is_file():
        need(read_json(p)[0] == plan, "automatic KV plan changed on resume")
    else:
        write(p, plan)
    results = {}
    for name, spec, rate, count in CASES:
        work = args.study / "cases" / spec / "WORKLOAD.json"
        _, _, manifest = load(args.study, work, 1800, False)
        need(manifest["source_rate"] == rate and len(manifest["roots"]) == count, "wrong arrival trace")
        need(program_hashes(REPO / "programs") == source and sha(FIT.read_bytes()) == fit_sha256,
             "experiment inputs changed between arms")
        for retry in range(4):
            out, reused = next_attempt(args.out, name)
            if reused:
                print(f"REUSED_RATE={rate} PATH={out}", flush=True)
                break
            wait_gpu(args.out)
            print(f"START_RATE={rate} PATH={out}", flush=True)
            log = args.out / f"{out.name}.launcher.log"
            with log.open("x") as stream:
                child = subprocess.run([
                    sys.executable, "-B", str(HERE / "launch_pair.py"),
                    "--gpu", "2", "--gpu-uuid", GPU_UUID, "--study", str(args.study),
                    "--workload", str(work), "--model", str(args.model), "--out", str(out),
                    "--window", "1800", "--slots", "128", "--auto-kv", "--engine-default-execution",
                    "--single-arm", "--preemption", "--ablation", "full",
                ], stdout=stream, stderr=subprocess.STDOUT)
            if child.returncode == 0:
                break
            need(retry < 3 and retryable(out, log.read_text()),
                 f"GPU2 {name} stopped; see {log}")
            print(f"RETRY_RATE={rate}; preserve {out} and wait for an exclusive GPU", flush=True)
            time.sleep(3)
        row, _ = read_json(out / "SINGLE.json")
        config = row["runtime"]
        argv = config["argv"]
        need(row["gate"] == "PASS" and row["manifest"] == manifest and row["fit_sha256"] == fit_sha256
             and config["program_sha256"] == source and config["device_uuid"] == GPU_UUID
             and config["proactive_preemption"] and not config["wide_bank"]
             and config["kv_sizing"] == dict(mode="native_auto", device_memory_fraction=None)
             and argv[argv.index("--max-num-seqs") + 1] == "128"
             and not {"--kv-cache-memory-bytes", "--gpu-memory-utilization", "--enforce-eager"} & set(argv)
             and row["kv_capacity_tokens"] > 0, "automatic KV runtime did not match the plan")
        running = out / "ours1"
        need(verify_engine_config(running, config, fit_sha256) == row["ablation_engine"],
             "engine configuration receipt changed")
        rate_ref = args.reference / name
        result = dict(totals=row["metrics"]["all"], kv_capacity_tokens=row["kv_capacity_tokens"], path=str(out))
        for label, prior in (("vs_32_fixed", rate_ref / "oursnew/ours1/http"),
                             ("vs_official_anew", rate_ref / "anew/http")):
            comparison = paired_report(prior, running / "http")
            write(out / (label.upper() + ".json"), comparison)
            result[label] = dict(relative_credit=comparison["relative_credit"],
                                 timely_delta=comparison["variant"]["timely"] - comparison["baseline"]["timely"],
                                 first_stage=comparison["first_stage"])
        results[str(rate)] = result
        write(args.out / "PROGRESS.json", results)
        print(f"DONE_RATE={rate}", result["totals"], "kv_tokens", row["kv_capacity_tokens"], flush=True)
    write(args.out / "SWEEP.json", dict(gate="PASS", plan=plan, rates=results))
    print("AUTOKV_SWEEP_PASS", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "model", "reference", "out"):
        ap.add_argument(f"--{name}", required=True, type=lambda v: Path(v).resolve())
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
