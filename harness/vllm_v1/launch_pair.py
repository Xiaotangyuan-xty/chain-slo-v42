"""Run an exclusive-GPU frozen replay, optionally as a sequential pair."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from urllib.request import urlopen

from replay_http import audited_trace, compare, dump, need, read_json


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIT = REPO / "assets" / "OURS1_FIT_MODEL.json"
SUCCESS = {"FINISHED_LENGTH_CAPPED"}
CONFIG_RECEIPT = "ENGINE_CONFIG.json"
TUNING_MODES = ("baseline", "zombie", "fast", "zombie_fast")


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


def verify_engine_config(work, config, fit_sha256, *, server_pid=None):
    path = work / CONFIG_RECEIPT
    need(path.is_file(), "missing engine configuration receipt")
    row, digest = read_json(path)
    pid = row.get("pid")
    expected = dict(
        schema=1, pid=pid, ablation=config["ablation"], wide_bank=config["wide_bank"],
        proactive_preemption=config["proactive_preemption"], fit_sha256=fit_sha256,
        scheduler_sha256=config["program_sha256"]["v1_scheduler.py"],
    )
    if "tuning" in config:
        expected.update(tuning=config["tuning"], zombie_only=config["zombie_only"],
                        full_batch_fast=config["full_batch_fast"])
    if config.get("tensor_parallel_size") == 2:
        crossover = row.get("kv_bw_crossover")
        profile = row.get("kv_bw_profile")
        need(type(crossover) in (int, float) and math.isfinite(crossover) and crossover > 0
             and profile in ("qwen3_moe_geomean_weights", "dense_weights"),
             "TP=2 did not bind a valid KV-BW profile")
        expected.update(tensor_parallel_size=2, kv_bw_profile=profile,
                        kv_bw_crossover=crossover)
    need(type(pid) is int and pid > 0 and row == expected,
         "engine configuration does not match the launcher")
    if server_pid is not None:
        need(os.getpgid(pid) == server_pid, "configuration receipt is not from this server")
    return dict(effective=row, sha256=digest)


def tuning_telemetry(work, config, *, require_saturation=True):
    start, _ = read_json(work / "http" / "START.json")
    samples, full_samples, waits = [], [], []
    counts = Counter()
    for line in (work / "tuning.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not start["origin"] <= row["time"] < start["cutoff"]:
            continue
        if row["event"] == "schedule":
            samples.append(row["cpu_ms"])
            waits.append(row["waiting"])
            if row["full"]:
                full_samples.append(row["cpu_ms"])
            counts["fast_samples"] += row["fast"]
        else:
            need(row["event"] == "preempt", "unknown tuning event")
            counts[row["path"] + "_preempted_requests"] += 1
            if row["reason"] is not None:
                counts["proactive_" + row["reason"]] += 1
    need(samples and (full_samples or not require_saturation), "missing scheduling samples")
    need(not config["zombie_only"] or not counts["proactive_forecast_positive"],
         "zombie-only displaced a healthy request")
    need(config["full_batch_fast"] or not counts["fast_samples"], "unexpected fast-path use")
    if require_saturation and config["full_batch_fast"]:
        need(counts["fast_samples"], "fast path did not run in the saturated window")

    def quantiles(values):
        if not values:
            return None
        ordered = sorted(values)
        return dict(count=len(values), p50=ordered[len(values) // 2],
                    p95=ordered[min(len(values) - 1, int(len(values) * .95))],
                    max=ordered[-1])

    return dict(scheduler_cpu_ms=quantiles(samples), full_batch_cpu_ms=quantiles(full_samples),
                waiting=quantiles(waits), counters=dict(counts))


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
    need(uuid == args.gpu_uuid and int(memory) <= 16 and not pids(args.gpu),
         f"GPU{args.gpu} is not idle or does not match its authorized UUID")


def tp2_devices(first_uuid):
    need(os.environ.get("SLURM_JOB_ID", "").isdecimal() and bool(os.environ.get("CUDA_VISIBLE_DEVICES")),
         "TP=2 requires a real Slurm GPU allocation")
    uuids = subprocess.check_output(["slurm-gpu-uuids"], text=True).strip().split(",")
    pattern = r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
    need(len(uuids) == len(set(uuids)) == 2 and uuids[0] == first_uuid
         and all(re.fullmatch(pattern, gpu) for gpu in uuids), "invalid ordered TP=2 allocation")
    observed = json.loads(subprocess.check_output([
        sys.executable, "-B", "-c",
        "import json; from anew_official_entry import masked_uuids; print(json.dumps(masked_uuids()))",
    ], cwd=HERE, text=True))
    need(observed == uuids, "CUDA device order differs from the Slurm allocation")
    return tuple(SimpleNamespace(gpu=gpu, gpu_uuid=gpu) for gpu in uuids)


def devices_for(args):
    return getattr(args, "tp2_devices", None) or (args,)


def wait_owned_release(args, work, server_pgid, timeout=45):
    """Separate completed-arm cleanup from the next arm's strict idle check."""
    until = time.monotonic() + timeout
    while True:
        uuid, memory = (field.strip() for field in nv(args.gpu, "--query-gpu=uuid,memory.used").split(","))
        need(uuid == args.gpu_uuid, "GPU identity changed after replay")
        live = {}
        for pid in pids(args.gpu):
            try:
                live[pid] = os.getpgid(pid)
            except ProcessLookupError:
                continue
        own = [pid for pid, pgid in live.items() if pgid == server_pgid]
        free = not live and int(memory) <= 16
        expired = time.monotonic() >= until
        if not own and (free or live or expired):
            dump(work / "GPU_RELEASE.json", dict(
                owned_compute_released=True, idle_for_next_arm=free,
                registered_server_pgid=server_pgid, gpu_uuid=uuid, memory_mib=int(memory),
                foreign_compute_pids=sorted(live),
            ))
            return
        need(not expired, "owned GPU compute processes did not release after shutdown")
        time.sleep(0.5)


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
    for dev in devices_for(args):
        idle(dev)
    # V1 appends a UUID to its Unix socket path. Put each arm's IPC in a
    # private short directory; the artifact directory can be arbitrarily long.
    with TemporaryDirectory(prefix="o1_", dir="/tmp") as ipc_dir:
        return launch_with_ipc(args, arm, ipc_dir)


def launch_with_ipc(args, arm, ipc_dir):
    work = args.out / arm
    work.mkdir()
    programs = args.reference_programs if arm == "reference" else REPO / "programs"
    ablation = getattr(args, "ablation", None)
    tuning = getattr(args, "tuning", None)
    devices = devices_for(args)
    is_tp2 = len(devices) == 2
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=args.gpu_uuid,
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1", VLLM_PLUGINS="",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONPATH=str(programs),
               OURS1_FIT_PATH=str(FIT),
               TMPDIR=ipc_dir, VLLM_RPC_BASE_PATH=ipc_dir,
               OURS1_V1_WIDE_BANK="1" if wide_bank_enabled(args, arm) else "0",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OURS1_V1_PREEMPTION="1" if (args.preemption and arm != "native") else "0")
    if is_tp2:
        env.update(CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"],
                   VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_HOST_IP="127.0.0.1",
                   NCCL_SOCKET_IFNAME="lo", GLOO_SOCKET_IFNAME="lo")
        env.pop("RAY_ADDRESS", None)
    for key, leaf in (("XDG_CACHE_HOME", "xdg"), ("VLLM_CACHE_ROOT", "vllm"),
                      ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("HF_HOME", "hf")):
        path = args.out / "cache" / leaf
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    for key in ("OURS1_V1_REPLAY_AUDIT", "OURS1_V1_SMOKE_AUDIT", "OURS1_V1_SLOT_TRACE",
                "OURS1_V1_ABLATION", "OURS1_V1_CONFIG_RECEIPT", "OURS1_V1_TUNING",
                "OURS1_V1_TUNING_TRACE"):
        env.pop(key, None)
    if ablation is not None:
        env["OURS1_V1_ABLATION"] = ablation
        env["OURS1_V1_CONFIG_RECEIPT"] = str(work / CONFIG_RECEIPT)
    if tuning is not None:
        env["OURS1_V1_TUNING"] = tuning
        env["OURS1_V1_TUNING_TRACE"] = str(work / "tuning.jsonl")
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
    auto_kv = getattr(args, "auto_kv", False)
    memory = args.memory
    if memory is None and not auto_kv:
        memory = 0.72  # Preserve the historical profile for existing launch modes.
    memory_args = [] if memory is None else ["--gpu-memory-utilization", str(memory)]
    argv = [str(Path(sys.executable).with_name("vllm")), "serve", str(args.model),
            "--served-model-name", "ours1-replay", "--host", "127.0.0.1", "--port", str(port),
            "--dtype", "bfloat16", "--attention-backend", "FLASH_ATTN",
            "--tensor-parallel-size", str(len(devices)), "--max-model-len", "8192", "--generation-config", "vllm",
            "--max-num-seqs", str(args.slots), "--max-num-batched-tokens", "2048",
            *memory_args, "--no-async-scheduling",
            "--no-enable-prefix-caching", "--scheduler-cls", sched]
    if not getattr(args, "engine_default_execution", False):
        argv.insert(argv.index("--attention-backend"), "--enforce-eager")
    if args.kv_cache_bytes is not None:
        argv += ["--kv-cache-memory-bytes", str(args.kv_cache_bytes)]
    if is_tp2:
        argv += ["--distributed-executor-backend", "mp", "--disable-custom-all-reduce", "--block-size", "16"]
    config = dict(argv=argv, device=args.gpu, device_uuid=args.gpu_uuid,
                  program_sha256=program_hashes(programs),
                  wide_bank=env["OURS1_V1_WIDE_BANK"] == "1" and arm != "native",
                  proactive_preemption=env["OURS1_V1_PREEMPTION"] == "1" and ablation not in ("no_preemption", "no_ft_no_preempt"))
    if ablation is not None:
        config["ablation"] = ablation
    if is_tp2:
        config.update(tensor_parallel_size=2, gpu_uuids=[dev.gpu_uuid for dev in devices],
                      worker_start_method="spawn", custom_all_reduce_disabled=True)
    if auto_kv:
        config["kv_sizing"] = dict(mode="native_auto", device_memory_fraction=memory)
    if tuning is not None:
        config.update(tuning=tuning, zombie_only=tuning in ("zombie", "zombie_fast"),
                      full_batch_fast=tuning in ("fast", "zombie_fast"))
    dump(work / "SERVER_CONFIG.json", config)
    print(f"starting {arm}, GPU{args.gpu}, logs {work}", flush=True)
    with (work / "server.log").open("x") as server_log, (work / "client.log").open("x") as client_log:
        server = subprocess.Popen(argv, env=env, stdout=server_log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        client = None
        try:
            end = time.monotonic() + (600 if getattr(args, "engine_default_execution", False) else 240)
            while True:
                need(server.poll() is None and time.monotonic() < end, "vLLM failed to become ready")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.8)

            def ownership():
                for index, dev in enumerate(devices):
                    running = pids(dev.gpu)
                    need(server.poll() is None and running
                         and all(os.getpgid(pid) == server.pid for pid in running),
                         "GPU compute processes are not exclusively from this server")
                    values = nv(dev.gpu, "--query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu")
                    name = f"gpu-samples.rank-{index}.jsonl" if is_tp2 else "gpu-samples.jsonl"
                    with (work / name).open("a") as stream:
                        memory, utilization, clock, mem_clock, temperature = map(int, values.split(","))
                        print(json.dumps(dict(time=time.monotonic(), memory_mib=memory, busy_pct=utilization,
                                              sm_mhz=clock, mem_mhz=mem_clock, temperature_c=temperature)),
                              file=stream)

            ownership()
            engine_config = None
            if ablation is not None:
                engine_config = verify_engine_config(
                    work, config, hashlib.sha256(FIT.read_bytes()).hexdigest(), server_pid=server.pid,
                )
                print(f"ENGINE_CONFIG_PASS={ablation}", flush=True)
                if getattr(args, "ablation_startup_check", False):
                    return engine_config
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
            return engine_config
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
            for index, dev in enumerate(devices):
                path = work / f"gpu-{index}" if is_tp2 else work
                if is_tp2:
                    path.mkdir()
                wait_owned_release(dev, path, server.pid)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True, type=int)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--tp", type=int, choices=(1, 2), default=1)
    ap.add_argument("--study", required=True, type=Path)
    ap.add_argument("--workload", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--window", type=float)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--engine-default-execution", action="store_true",
                    help="let V1 enable its supported compilation and CUDA graphs")
    ap.add_argument("--reference-programs", type=Path,
                    help="load a frozen Ours1 V1 programs/ snapshot (the reference in pair mode)")
    arm_mode = ap.add_mutually_exclusive_group()
    arm_mode.add_argument("--single-arm", action="store_true", help="audit one Ours1 arm without a comparator")
    arm_mode.add_argument("--native-single-arm", action="store_true",
                          help="audit only upstream FCFS with the exact-length replay hook")
    ap.add_argument("--ablation", help="one registered Ours1 V1 component, or full (single-arm only)")
    ap.add_argument("--ablation-startup-check", action="store_true",
                    help="verify the ablation receipt on GPU without running a replay")
    ap.add_argument("--tuning", choices=TUNING_MODES, help="run an instrumented V1 policy arm")
    ap.add_argument("--ablation-matrix", action="store_true",
                    help="allow the GPU0/1/2 bookended ablation comparison without requiring saturation")
    banking = ap.add_mutually_exclusive_group()
    banking.add_argument("--wide-bank", action="store_true", help="opt in to wide-cohort slot banking")
    banking.add_argument("--wide-bank-ablation", action="store_true",
                         help="use the identical Ours1 source with banking off versus on")
    ap.add_argument("--memory", type=float, help="explicit GPU memory fraction (optional with --auto-kv)")
    sizing = ap.add_mutually_exclusive_group()
    sizing.add_argument("--kv-cache-bytes", type=int)
    sizing.add_argument("--auto-kv", action="store_true",
                        help="profile KV memory with the engine's native automatic budget")
    ap.add_argument("--preemption", action="store_true", help="enable the guarded Ours1-only recompute policy")
    ap.add_argument("--preemption-probe", action="store_true", help="verify replacement on a two-slot server")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    if args.tp == 2 and (
        args.gpu != 0 or not (args.single_arm or args.native_single_arm)
        or args.tuning is not None or args.reference_programs or args.preemption
        or args.wide_bank or args.wide_bank_ablation or args.auto_kv
    ):
        ap.error("TP=2 supports local fixed-KV single arms only")
    if args.ablation_matrix and (args.gpu not in (0, 1, 2) or not args.single_arm or args.tuning is None):
        ap.error("--ablation-matrix requires an instrumented Ours1 arm on GPU0, GPU1 or GPU2")
    if args.tuning is not None:
        if args.gpu == 1 or args.ablation_matrix:
            if args.ablation is None or (args.ablation != "full" and args.tuning != "zombie_fast"):
                ap.error("matrix tuning requires full policy or one ablation of zombie_fast")
        elif args.gpu != 2 or args.ablation != "full":
            ap.error("GPU2 tuning requires --ablation full")
    if args.ablation_startup_check and args.ablation is None:
        ap.error("--ablation-startup-check requires --ablation")
    if args.auto_kv and (not args.single_arm or args.reference_programs or args.tuning is not None):
        ap.error("--auto-kv is for non-tuning --single-arm runs with local source")
    if args.ablation is not None:
        if not args.single_arm or args.reference_programs or args.wide_bank:
            ap.error("--ablation requires --single-arm, local source, and banking off")
        # Append rather than prepend: absolute ours1.* is unique, while the
        # launcher's local replay imports must continue resolving here.
        sys.path.append(str(REPO / "programs"))
        from ours1.v1_policy import ABLATIONS
        if args.ablation not in ("full", *ABLATIONS):
            ap.error(f"unknown --ablation: {args.ablation!r}")
    if args.preemption_probe and (args.smoke or not args.preemption or args.slots != 2):
        ap.error("--preemption-probe requires --slots 2 --preemption and no --smoke")
    if args.single_arm and (
        (args.smoke and args.tp == 1) or args.preemption_probe or args.reverse or args.wide_bank_ablation
        or (args.kv_cache_bytes is None and not args.auto_kv)
    ):
        ap.error("--single-arm requires a KV sizing mode and a timed run without pair-only options")
    if args.native_single_arm and (
        args.reference_programs or args.preemption or (args.smoke and args.tp == 1) or args.preemption_probe
        or args.reverse or args.wide_bank_ablation or args.wide_bank or args.kv_cache_bytes is None
    ):
        ap.error("--native-single-arm requires fixed KV bytes and native FCFS only")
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
    if args.tp == 2:
        need(read_json(args.model / "config.json")[0]["model_type"] in ("qwen3_moe", "qwen2", "llama"),
             "unsupported model_type for TP=2")
        args.tp2_devices = tp2_devices(args.gpu_uuid)
    args.out.mkdir(exist_ok=False)
    dump(args.out / "TRANSPORT_LIMIT.json", dict(
        inherited_soft=soft, hard=hard,
        effective_soft=resource.getrlimit(resource.RLIMIT_NOFILE)[0], request_retries=0,
    ))

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    with ExitStack() as locks:
        for gpu in sorted(dev.gpu_uuid for dev in devices_for(args)):
            fd = os.open(f"/tmp/xty_ours1_{gpu}.lock", os.O_CREAT | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
            locks.callback(os.close, fd)
            identity = os.fstat(fd)
            need(stat.S_ISREG(identity.st_mode) and identity.st_uid == os.getuid(), "foreign GPU lock")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.single_arm or args.native_single_arm:
            arm = "native" if args.native_single_arm else "reference" if args.reference_programs else "ours1"
            expected = program_hashes(args.reference_programs or REPO / "programs")
            engine_config = launch(args, arm)
            work = args.out / arm
            config, _ = read_json(work / "SERVER_CONFIG.json")
            fit_sha256 = hashlib.sha256(FIT.read_bytes()).hexdigest()
            need(config["program_sha256"] == expected and
                 program_hashes(args.reference_programs or REPO / "programs") == expected,
                 "running scheduler snapshot changed")
            need(config["wide_bank"] == args.wide_bank and
                 config["proactive_preemption"] == (args.preemption and args.ablation not in ("no_preemption", "no_ft_no_preempt")),
                 "single-arm settings changed")
            if args.ablation is not None:
                need(config["ablation"] == args.ablation and
                     verify_engine_config(work, config, fit_sha256) == engine_config,
                     "engine configuration changed after startup")
            if args.ablation_startup_check:
                dump(args.out / "STARTUP.json", dict(gate="PASS", ablation_engine=engine_config,
                                                   kv_capacity_tokens=kv_capacity(work)))
                return
            result, attempted, finished = audited_trace(work / "http")
            if arm != "native":
                telemetry = slot_steps(work)
                need(args.wide_bank or telemetry["bank_model_steps"] == 0,
                     "disabled wide bank reserved slots")
                result["wide_bank_slot_steps"] = telemetry
            result.update(arm=arm, runtime=config, kv_capacity_tokens=kv_capacity(work),
                          fit_sha256=fit_sha256,
                          attempted_inputs=len(attempted), finished_prompt_receipts=len(finished))
            if engine_config is not None:
                result["ablation_engine"] = engine_config
            if args.tuning is not None:
                need(config["tuning"] == args.tuning, "tuning setting changed during replay")
                result["tuning_telemetry"] = tuning_telemetry(
                    work, config, require_saturation=args.gpu != 1 and not args.ablation_matrix,
                )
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
