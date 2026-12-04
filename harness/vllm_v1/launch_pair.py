"""Run an exclusive-GPU frozen replay, optionally as a sequential pair."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

from replay_http import audited_trace, compare, dump, need, read_json


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIT = REPO / "assets" / "OURS1_FIT_MODEL.json"
SUCCESS = {"FINISHED_LENGTH_CAPPED"}


def program_hashes(programs):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((programs / "ours1").glob("*.py"))}


def wide_bank_enabled(args, arm):
    if arm == "native":
        return False
    return arm == "ours1" if args.wide_bank_ablation else args.wide_bank


def kv_capacity(work):
    log = (work / "server.log").read_text()
    matches = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", log)
    need(len(matches) == 1, "missing or ambiguous native KV capacity receipt")
    return int(matches[0].replace(",", ""))


def slot_steps(work):
    start, _ = read_json(work / "http" / "START.json")
    counts = dict(model_steps=0, bank_model_steps=0, reserved_slot_steps=0,
                  empty_slot_steps=0, reserved_and_empty_slot_steps=0)
    with (work / "slot-steps.log").open(encoding="utf-8") as stream:
        for line in stream:
            stamp, bank, idle = line.split()
            if not start["origin"] <= float(stamp) < start["cutoff"]:
                continue
            bank, idle = int(bank), int(idle)
            need(0 <= bank and 0 <= idle, "invalid slot-step receipt")
            counts["model_steps"] += 1
            counts["bank_model_steps"] += bool(bank)
            counts["reserved_slot_steps"] += bank
            counts["empty_slot_steps"] += idle
            counts["reserved_and_empty_slot_steps"] += min(bank, idle)
    need(counts["model_steps"] > 0, "no model steps within the formal window")
    return counts


def nv(gpu, field):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), field, "--format=csv,noheader,nounits"], text=True,
    ).strip()


def pids(gpu):
    return {int(row.split(",")[0]) for row in nv(gpu, "--query-compute-apps=pid").splitlines()
            if row.split(",")[0].strip().isdigit()}


def idle(args):
    uuid, memory = (s.strip() for s in nv(args.gpu, "--query-gpu=uuid,memory.used").split(","))
    need(uuid == args.gpu_uuid and int(memory) == 0 and not pids(args.gpu),
         f"GPU{args.gpu} is not idle or does not match its authorized UUID")


def wait_run(process, timeout, ownership=None):
    end = time.monotonic() + timeout
    while process.poll() is None:
        if ownership is not None:
            ownership()
        if time.monotonic() >= end:
            process.terminate()
            raise TimeoutError("replay client exceeded its time budget")
        time.sleep(2)
    need(process.returncode == 0, f"replay client exited {process.returncode}")


def check_audits(out, pair):
    expected = pair["same_prompt_receipts"]
    for arm in ("native", "ours1"):
        events = [json.loads(line) for line in (out / arm / "replay-audit.jsonl").read_text().splitlines()]
        bound = {e["request_id"]: e for e in events if e["event"] == "bound"}
        done = {e["request_id"]: e for e in events if e["event"] == "finished"}
        need(len(events) == 2 * expected and len(bound) == expected and bound.keys() == done.keys(),
             "each frozen request must bind, finish and release its private target")
        need(all(e["actual"] == e["target"] == bound[k]["target"] and
                 e["declared_cap"] == bound[k]["declared_cap"] and e["status"] in SUCCESS
                 for k, e in done.items()), "engine did not preserve declared cap and exact output")
    events = [json.loads(line) for line in (out / "ours1" / "workflow-audit.jsonl").read_text().splitlines()]
    need(not any(e["event"] == "invalid_metadata" for e in events), "invalid or bypassed workflow metadata")
    bind = {e["request_id"]: e for e in events if e["event"] == "bind"}
    dispatch = {e["request_id"] for e in events if e["event"] == "first_dispatch"}
    need(len(bind) == expected and bind.keys() == dispatch, "not all chains used the custom scheduler")
    seen = set()
    for event in events:
        if event["event"] == "bind":
            seen.add((event["chain_id"], event["stage"], event["member"]))
        if event["event"] == "first_dispatch":
            r = bind[event["request_id"]]
            need(all((r["chain_id"], r["stage"], k) in seen for k in range(r["widths"][r["stage"]])),
                 "native dispatch broke Cohort submission barrier")
    plans = [e for e in events if e["event"] == "plan"]
    need(any(p["hidden"] for p in plans) and any(p["fit_estimates"] for p in plans),
         "smoke did not actually exercise both Cohort and FIT")
    return dict(fit_estimates=sum(p["fit_estimates"] for p in plans),
                fast_track_planned=sum(len(p.get("fast_track", ())) for p in plans),
                standby_refill_planned=sum(len(p.get("standby_refill", ())) for p in plans),
                fast_track_dispatches=sum(e.get("path") == "fast_track" for e in events),
                standby_refill_dispatches=sum(e.get("path") == "standby_refill" for e in events),
                handoff_reserved_plans=sum(bool(p.get("handoff_reserved")) for p in plans),
                wide_reserved_plans=sum(bool(p.get("wide_reserved")) for p in plans),
                wide_hold_dispatches=sum(e.get("path") == "wide_hold" for e in events),
                replacements=sum(e["event"] == "replacement" for e in events))


def launch(args, arm):
    idle(args)
    # V1 appends a UUID to its Unix socket path. Put each arm's IPC in a
    # private short directory; the artifact directory can be arbitrarily long.
    with TemporaryDirectory(prefix="o1_", dir="/tmp") as ipc_dir:
        launch_with_ipc(args, arm, ipc_dir)


def launch_with_ipc(args, arm, ipc_dir):
    work = args.out / arm
    work.mkdir()
    programs = args.reference_programs if arm == "reference" else REPO / "programs"
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=args.gpu_uuid,
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1", VLLM_PLUGINS="",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONPATH=str(programs),
               OURS1_FIT_PATH=str(FIT),
               TMPDIR=ipc_dir, VLLM_RPC_BASE_PATH=ipc_dir,
               OURS1_V1_WIDE_BANK="1" if wide_bank_enabled(args, arm) else "0",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OURS1_V1_PREEMPTION="1" if (args.preemption and arm != "native") else "0")
    for key, leaf in (("XDG_CACHE_HOME", "xdg"), ("VLLM_CACHE_ROOT", "vllm"),
                      ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("HF_HOME", "hf")):
        path = args.out / "cache" / leaf
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    for key in ("OURS1_V1_REPLAY_AUDIT", "OURS1_V1_SMOKE_AUDIT", "OURS1_V1_SLOT_TRACE"):
        env.pop(key, None)
    if args.smoke or args.preemption_probe:
        env["OURS1_V1_REPLAY_AUDIT"] = str(work / "replay-audit.jsonl")
        if arm == "ours1":
            env["OURS1_V1_SMOKE_AUDIT"] = str(work / "workflow-audit.jsonl")
    if args.wide_bank_ablation or args.single_arm:
        env["OURS1_V1_SLOT_TRACE"] = str(work / "slot-steps.log")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    sched = ("ours1.v1_replay.ReplayScheduler" if arm == "native" else
             "ours1.v1_scheduler.ChainScheduler")
    argv = [str(Path(sys.executable).with_name("vllm")), "serve", str(args.model),
            "--served-model-name", "ours1-replay", "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "bfloat16", "--enforce-eager", "--attention-backend", "FLASH_ATTN",
            "--tensor-parallel-size", "1", "--max-model-len", "8192", "--generation-config", "vllm",
            "--max-num-seqs", str(args.slots), "--max-num-batched-tokens", "2048",
            "--gpu-memory-utilization", str(args.memory), "--no-async-scheduling",
            "--no-enable-prefix-caching", "--scheduler-cls", sched]
    if args.kv_cache_bytes is not None:
        argv += ["--kv-cache-memory-bytes", str(args.kv_cache_bytes)]
    dump(work / "SERVER_CONFIG.json", dict(argv=argv, device=args.gpu, device_uuid=args.gpu_uuid,
                                          program_sha256=program_hashes(programs),
                                          wide_bank=env["OURS1_V1_WIDE_BANK"] == "1" and arm != "native",
                                          proactive_preemption=env["OURS1_V1_PREEMPTION"] == "1"))
    print(f"starting {arm}, GPU{args.gpu}, logs {work}", flush=True)
    with (work / "server.log").open("x") as server_log, (work / "client.log").open("x") as client_log:
        server = subprocess.Popen(argv, env=env, stdout=server_log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        client = None
        try:
            end = time.monotonic() + 240
            while True:
                need(server.poll() is None and time.monotonic() < end, "vLLM failed to become ready")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.8)

            def ownership():
                running = pids(args.gpu)
                need(server.poll() is None and running and all(os.getpgid(pid) == server.pid for pid in running),
                     "GPU compute processes are not exclusively from this server")
                values = nv(args.gpu, "--query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu")
                with (work / "gpu-samples.jsonl").open("a") as stream:
                    memory, utilization, clock, mem_clock, temperature = map(int, values.split(","))
                    print(json.dumps(dict(time=time.monotonic(), memory_mib=memory, busy_pct=utilization,
                                          sm_mhz=clock, mem_mhz=mem_clock, temperature_c=temperature)),
                          file=stream)

            ownership()
            if args.preemption_probe:
                request = [sys.executable, "-B", str(HERE / "probe_preemption.py"),
                           "--port", str(port)]
            else:
                request = [sys.executable, "-B", str(HERE / "replay_http.py"), "run",
                           "--study", str(args.study), "--workload", str(args.workload),
                           "--out", str(work / "http"), "--url", url, "--model", "ours1-replay"]
                if args.window is not None:
                    request += ["--window", str(args.window)]
                if args.smoke:
                    request.append("--smoke")
            client = subprocess.Popen(request, env=env, stdout=client_log, stderr=subprocess.STDOUT)
            window = args.window or read_json(args.workload)[0]["H"]
            wait_run(client, window + 600, ownership)
        finally:
            if client is not None and client.poll() is None:
                client.terminate()
                try:
                    client.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    client.kill()
                    client.wait(timeout=5)
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=10)
            for _ in range(30):
                if not pids(args.gpu):
                    break
                time.sleep(0.5)
            idle(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--study", required=True, type=Path)
    ap.add_argument("--workload", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--window", type=float)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--reference-programs", type=Path,
                    help="load a frozen Ours1 V1 programs/ snapshot (the reference in pair mode)")
    ap.add_argument("--single-arm", action="store_true", help="audit one Ours1 arm without a comparator")
    banking = ap.add_mutually_exclusive_group()
    banking.add_argument("--wide-bank", action="store_true", help="opt in to wide-cohort slot banking")
    banking.add_argument("--wide-bank-ablation", action="store_true",
                         help="use the identical Ours1 source with banking off versus on")
    ap.add_argument("--memory", type=float, default=0.72)
    ap.add_argument("--kv-cache-bytes", type=int)
    ap.add_argument("--preemption", action="store_true", help="enable the guarded Ours1-only recompute policy")
    ap.add_argument("--preemption-probe", action="store_true", help="verify replacement on a two-slot server")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    if args.preemption_probe and (args.smoke or not args.preemption or args.slots != 2):
        ap.error("--preemption-probe requires --slots 2 --preemption and no --smoke")
    if args.single_arm and (
        args.smoke or args.preemption_probe or args.reverse or args.wide_bank_ablation
        or args.kv_cache_bytes is None
    ):
        ap.error("--single-arm requires fixed KV bytes and a timed run without pair-only options")
    if args.wide_bank_ablation and (
        args.reference_programs or args.smoke or args.preemption_probe or args.kv_cache_bytes is None
    ):
        ap.error("--wide-bank-ablation requires a timed pair with --kv-cache-bytes and no reference snapshot")
    if args.reference_programs is not None:
        if args.smoke or args.preemption_probe or args.kv_cache_bytes is None:
            ap.error("--reference-programs requires a timed replay with --kv-cache-bytes")
        args.reference_programs = args.reference_programs.resolve()
        reference = program_hashes(args.reference_programs)
        current = program_hashes(REPO / "programs")
        changed = {"v1_policy.py", "v1_scheduler.py"}
        need(reference.keys() == current.keys() and changed <= reference.keys()
             and all(reference[k] == current[k] for k in reference.keys() - changed),
             "reference can change only Ours1 V1 policy and scheduler files")
    # Overload replay deliberately has no connector concurrency cap. A low
    # inherited SSH limit must not turn GPU waiting into transport errors.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need(hard == resource.RLIM_INFINITY or hard >= 65536, "insufficient hard file-descriptor limit")
    if soft != resource.RLIM_INFINITY and soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))
    for key in ("study", "workload", "model", "out"):
        setattr(args, key, getattr(args, key).resolve())
    args.out.mkdir(exist_ok=False)
    dump(args.out / "TRANSPORT_LIMIT.json", dict(
        inherited_soft=soft, hard=hard,
        effective_soft=resource.getrlimit(resource.RLIMIT_NOFILE)[0], request_retries=0,
    ))

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    with open(f"/tmp/xuetianyou_ours1_a40_gpu{args.gpu}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.single_arm:
            arm = "reference" if args.reference_programs else "ours1"
            expected = program_hashes(args.reference_programs or REPO / "programs")
            launch(args, arm)
            work = args.out / arm
            result, attempted, finished = audited_trace(work / "http")
            config, _ = read_json(work / "SERVER_CONFIG.json")
            need(config["program_sha256"] == expected and
                 program_hashes(args.reference_programs or REPO / "programs") == expected,
                 "running scheduler snapshot changed")
            need(config["wide_bank"] == args.wide_bank and
                 config["proactive_preemption"] == args.preemption, "single-arm settings changed")
            telemetry = slot_steps(work)
            need(args.wide_bank or telemetry["bank_model_steps"] == 0,
                 "disabled wide bank reserved slots")
            result.update(arm=arm, runtime=config, kv_capacity_tokens=kv_capacity(work),
                          fit_sha256=hashlib.sha256(FIT.read_bytes()).hexdigest(),
                          attempted_inputs=len(attempted), finished_prompt_receipts=len(finished),
                          wide_bank_slot_steps=telemetry)
            dump(args.out / "SINGLE.json", result)
            print(json.dumps(dict(gate=result["gate"], source_rate=result["manifest"]["source_rate"],
                                  window_seconds=result["manifest"]["window_seconds"],
                                  totals=result["metrics"]["all"])), flush=True)
            return
        if args.preemption_probe:
            launch(args, "ours1")
            work = args.out / "ours1"
            data, _ = read_json(work / "client.log")
            events = [json.loads(r) for r in (work / "workflow-audit.jsonl").read_text().splitlines()]
            roles = {r["request_id"]: r["chain_id"] for r in events if r["event"] == "bind"}
            changes = [r for r in events if r["event"] == "replacement"]
            need(any(
                [roles[i] for i in move["replacement"]] == ["probe-replacement"]
                and all(roles[i].startswith("probe-victim-") for i in move["victims"])
                for move in changes
            ), "probe did not witness the guarded recompute replacement")
            need(data == {"replacement_tokens": 32, "victim_tokens": [512, 512]},
                 "a victim or its replacement did not reach the exact frozen target")
            result = dict(gate="PASS", replacements=len(changes), tokens=data)
            dump(args.out / "PREEMPTION_PROBE.json", result)
            print(json.dumps(result), flush=True)
            return
        baseline = "reference" if args.reference_programs else "wide_off" if args.wide_bank_ablation else "native"
        order = ("ours1", baseline) if args.reverse else (baseline, "ours1")
        for arm in order:
            launch(args, arm)
        result = compare(args.out / baseline / "http", args.out / "ours1" / "http")
        result.update(order=order, proactive_preemption=args.preemption)
        if baseline != "native":
            result[baseline] = result.pop("native")
            for row in result["by_group"].values():
                for metric in ("timely", "credit"):
                    row[f"{baseline}_{metric}"] = row.pop(f"native_{metric}")
        if baseline == "reference":
            result["reference_program_sha256"] = reference
        if args.wide_bank_ablation:
            before, after = (slot_steps(args.out / arm) for arm in ("wide_off", "ours1"))
            need(before["bank_model_steps"] == 0, "disabled wide bank reserved slots")
            result["wide_bank_slot_steps"] = {"off": before, "on": after}
        capacities = {}
        for arm in order:
            config, _ = read_json(args.out / arm / "SERVER_CONFIG.json")
            want = reference if arm == "reference" else program_hashes(REPO / "programs")
            need(config["program_sha256"] == want, "running scheduler snapshot changed")
            if args.wide_bank_ablation:
                need(config["wide_bank"] == (arm == "ours1") and
                     config["proactive_preemption"] == args.preemption, "wide-bank arm settings differ")
            capacities[arm] = kv_capacity(args.out / arm)
        need(len(set(capacities.values())) == 1, "native and Ours1 must have equal KV capacity")
        result["kv_capacity_tokens"] = capacities
        result["source_sha256"] = {
            str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted([
                *(REPO / "programs" / "ours1").glob("*.py"),
                *HERE.glob("*.py"), FIT,
            ])
            if not path.name.startswith(".")
        }
        if args.smoke:
            result["engine_audit"] = check_audits(args.out, result)
        dump(args.out / "PAIR.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
