"""Exclusive-GPU launcher & auditor for Vanilla vLLM V0 (native_v0 / ours_v0) replays (TP=1/2/4 + Qwen3-MoE)."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen


def v3_options(args):
    if args.v3 != "off" and args.mode != "ours_v0":
        raise ValueError("--v3 requires --mode ours_v0")
    if args.v3_interval <= 0 or not 0 < args.v3_threshold <= 1:
        raise ValueError("v3 interval must be positive and threshold in (0, 1]")
    if not math.isfinite(args.v3_margin) or args.v3_margin < 1:
        raise ValueError("--v3-margin must be finite and >= 1")
    return dict(mode=args.v3, interval=args.v3_interval, threshold=args.v3_threshold,
                margin=args.v3_margin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("native_v0", "ours_v0"), required=True)
    ap.add_argument("--ablation", choices=("full", "plus_a", "plus_ab", "plus_ac"), default="full")
    ap.add_argument("--v3", choices=("off", "a", "b", "ab", "bc", "abc"), default="off",
                    help="Throughput: a adaptive FIT, b decode recheck, c require a better waiting request")
    ap.add_argument("--v3-interval", type=int, default=64, help="Generated tokens between checks")
    ap.add_argument("--v3-threshold", type=float, default=0.45, help="Minimum continuation credit per weighted token")
    ap.add_argument("--v3-margin", type=float, default=1.25, help="Minimum replacement/continuation work density ratio")
    ap.add_argument("--domain-agnostic", action="store_true")
    ap.add_argument("--urgency-lambda", type=float, default=0.0)
    ap.add_argument("--urgency-delta-stages", type=float, default=1.0)
    ap.add_argument("--kv-knee-cap-ratio", type=float, default=0.5,
                    help="Stage-0 active-KV cap as a fraction of kv_parity_tokens (default: 0.5)")
    ap.add_argument("--gpu-uuid", default=None, help="Single GPU UUID (legacy alias)")
    ap.add_argument("--gpu-uuids", default=None, help="Comma-separated ordered GPU UUIDs")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--disable-custom-all-reduce", action="store_true")
    ap.add_argument("--hf-overlay", type=Path, default=None)
    ap.add_argument("--qwen3-moe-file", type=Path, default=None)
    ap.add_argument("--v0-python", type=Path, required=True)
    ap.add_argument("--client-python", type=Path, required=True)
    ap.add_argument("--vanilla-vllm-pkg", type=Path, required=True)
    ap.add_argument("--expected-vllm-root", type=Path, required=True)
    ap.add_argument("--programs-dir", type=Path, required=True)
    ap.add_argument("--harness-dir", type=Path, required=True)
    ap.add_argument("--fit-path", type=Path, required=True)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--workload", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=float, required=True)
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=512)
    ap.add_argument("--memory", type=float, default=0.90)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    options = v3_options(args)

    sys.path.insert(0, str(args.harness_dir.resolve()))
    from launch_pair import idle, pids, wait_owned_release, wait_run
    from replay_http import audited_trace, dump, load, need, read_json

    raw_uuids = args.gpu_uuids or args.gpu_uuid
    need(bool(raw_uuids), "must provide --gpu-uuids or --gpu-uuid")
    uuids = tuple(u.strip() for u in raw_uuids.split(",") if u.strip())
    need(len(uuids) == args.tp and len(set(uuids)) == args.tp,
         f"expected {args.tp} distinct GPU UUIDs, got {uuids}")
    devs = [SimpleNamespace(gpu=u, gpu_uuid=u) for u in uuids]

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need(hard == resource.RLIM_INFINITY or hard >= 65536, "insufficient NOFILE hard limit")
    if soft != resource.RLIM_INFINITY and soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))

    jobs, _, manifest = load(args.study.resolve(), args.workload.resolve(), args.window, args.smoke)
    if args.v3 != "off":
        # The replay harness can come from a different checkout. Fail before
        # launching the server if it cannot label requests or parse early stops.
        from replay_http import EARLY_STOPS, build_payload
        need({"early_stop_low_value", "early_stop_competition"}.issubset(EARLY_STOPS),
             "incompatible v3 replay outcomes")
        sample = next((stages for job, stages in jobs if job.get("request_type") == 1), None)
        need(sample is not None, "v3 requires explicit Throughput requests")
        payload = build_payload("check", "probe", sample, "probe", 0, 0, 1, request_type=1)
        need(json.loads(payload["vllm_xargs"]["ours1"]).get("request_type") == 1,
             "replay does not propagate request type")
    del jobs
    out = args.out.resolve()
    out.mkdir(exist_ok=False)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    receipt_path = out / "ENGINE_CONFIG.json"
    here = Path(__file__).resolve().parent

    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        UV_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("RAY_ADDRESS", None)
    env.pop("VLLM_USE_V1", None)
    if args.tp > 1:
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        env["NCCL_SOCKET_IFNAME"] = "lo"
        env["GLOO_SOCKET_IFNAME"] = "lo"

    ipc_tmp = Path(f"/tmp/xty_v0_{os.getpid()}_{port}")
    ipc_tmp.mkdir(parents=True, exist_ok=True)
    for key, leaf in (
        ("HF_HOME", "hf"),
        ("XDG_CACHE_HOME", "xdg"),
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TRITON_CACHE_DIR", "triton"),
    ):
        d = out / "cache" / leaf
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    env["TMPDIR"] = str(ipc_tmp)

    server_env = dict(env)
    py_paths = [
        str(args.vanilla_vllm_pkg.resolve()),
        str(here),
        str(args.programs_dir.resolve()),
    ]
    if args.hf_overlay is not None:
        ov = str(args.hf_overlay.resolve())
        py_paths.insert(1, ov)
        server_env["V0_ADAPTER_HF_OVERLAY"] = ov
    else:
        server_env.pop("V0_ADAPTER_HF_OVERLAY", None)
    if args.qwen3_moe_file is not None:
        qfile = str(args.qwen3_moe_file.resolve())
        qsite = str((here / "qwen3_site").resolve())
        py_paths.insert(0, qsite)
        server_env["V0_ADAPTER_QWEN3_MOE_FILE"] = qfile
    else:
        server_env.pop("V0_ADAPTER_QWEN3_MOE_FILE", None)
    server_env["PYTHONPATH"] = os.pathsep.join(py_paths)
    server_env["V0_ADAPTER_V3"] = json.dumps(options, allow_nan=False)
    server_env["V0_ADAPTER_ABLATION"] = args.ablation
    server_env["V0_ADAPTER_DOMAIN_AGNOSTIC"] = "1" if args.domain_agnostic else "0"
    server_env["V0_ADAPTER_URGENCY_LAMBDA"] = str(args.urgency_lambda)
    server_env["V0_ADAPTER_URGENCY_DELTA_STAGES"] = str(args.urgency_delta_stages)
    server_env["V0_ADAPTER_KV_KNEE_CAP_RATIO"] = str(args.kv_knee_cap_ratio)

    client_env = dict(env)
    client_env.pop("PYTHONPATH", None)
    client_env.pop("V0_ADAPTER_HF_OVERLAY", None)
    client_env.pop("V0_ADAPTER_QWEN3_MOE_FILE", None)

    argv = [
        str(args.v0_python), "-B", str(here / "v0_entry.py"),
        args.mode, str(receipt_path), ",".join(uuids),
        str(args.expected_vllm_root.resolve()), str(args.fit_path.resolve()),
        "--model", str(args.model.resolve()),
        "--served-model-name", "ours1-replay",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--max-model-len", "8192",
        "--max-num-seqs", str(args.slots),
        "--enable-chunked-prefill",
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--gpu-memory-utilization", str(args.memory),
        "--swap-space", "8",
        "--disable-log-requests",
        "--tensor-parallel-size", str(args.tp),
    ]
    if args.tp > 1:
        argv += ["--distributed-executor-backend", "mp"]
    if args.disable_custom_all_reduce or args.tp > 1:
        argv += ["--disable-custom-all-reduce"]

    dump(out / "SERVER_CONFIG.json", dict(
        arm=args.mode, argv=argv, gpu_uuid=uuids[0], gpu_uuids=list(uuids),
        tensor_parallel_size=args.tp, manifest=manifest,
        expected_vllm_root=str(args.expected_vllm_root.resolve()),
        hf_overlay=str(args.hf_overlay.resolve()) if args.hf_overlay else None,
        qwen3_moe_file=str(args.qwen3_moe_file.resolve()) if args.qwen3_moe_file else None,
    ))

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)

    with ExitStack() as stack:
        stack.callback(shutil.rmtree, ipc_tmp, True)
        for u in sorted(uuids):
            fd = os.open(f"/tmp/xty_ours1_{u}.lock",
                         os.O_CREAT | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
            stack.callback(os.close, fd)
            st = os.fstat(fd)
            need(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid(), "foreign GPU lock")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for dev in devs:
            idle(dev)

        server_log = stack.enter_context((out / "server.log").open("x"))
        client_log = stack.enter_context((out / "client.log").open("x"))
        server = subprocess.Popen(argv, env=server_env, stdout=server_log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        client = None
        try:
            deadline = time.monotonic() + float(args.startup_timeout)
            while True:
                need(server.poll() is None and time.monotonic() < deadline,
                     "vanilla V0 server failed to become ready; inspect server.log")
                try:
                    with urlopen(url + "/health", timeout=2) as resp:
                        if resp.status == 200 and receipt_path.is_file():
                            break
                except OSError:
                    pass
                time.sleep(1.0)

            runtime, _ = read_json(receipt_path)
            need(runtime["gate"] == "PASS" and runtime["arm"] == args.mode
                 and runtime.get("multiprocess_frontend") is True
                 and runtime.get("frontend_pid") == server.pid
                 and runtime.get("engine_pid") != server.pid
                 and runtime.get("tensor_parallel_size") == args.tp
                 and runtime.get("gpu_uuids") == list(uuids)
                 and not runtime["jitserve_loaded"],
                 "invalid vanilla V0 engine receipt")
            if args.mode == "ours_v0":
                exp_b, exp_c = {
                    "full": (True, True),
                    "plus_a": (False, False),
                    "plus_ab": (True, False),
                    "plus_ac": (False, True),
                }[args.ablation]
                need(
                    runtime.get("ablation") == args.ablation
                    and runtime.get("v3") == options
                    and runtime.get("adaptive_throughput") is ("a" in args.v3)
                    and runtime.get("recheck_throughput") is ("b" in args.v3)
                    and runtime.get("require_replacement") is ("c" in args.v3)
                    and runtime.get("domain_agnostic") is bool(args.domain_agnostic)
                    and runtime.get("fit_domain_agnostic") is bool(args.domain_agnostic)
                    and abs(float(runtime.get("urgency_lambda", -1.0)) - float(args.urgency_lambda)) < 1e-9
                    and abs(float(runtime.get("fit_urgency_lambda", -1.0)) - float(args.urgency_lambda)) < 1e-9
                    and (float(runtime.get("fit_urgency_delta_units", 0.0)) > 0.0) is (args.urgency_lambda > 0.0 and args.urgency_delta_stages > 0.0)
                    and runtime.get("kv_bw_work_enabled") is exp_b
                    and runtime.get("kv_knee_cap_enabled") is exp_c
                    and (runtime.get("kv_bw_crossover") is not None) is exp_b
                    and (runtime.get("fit_kv_bw_crossover") is not None) is exp_b
                    and (runtime.get("stage0_kv_cap_blocks") is not None) is exp_c,
                    f"ablation switch mismatch in receipt: expected {args.ablation} (B={exp_b}, C={exp_c}), got {runtime}",
                )
            print(f"VANILLA_V0_ENGINE_PASS={args.mode}", json.dumps(runtime), flush=True)

            def ownership():
                need(server.poll() is None, "vanilla V0 server stopped during replay")
                for dev in devs:
                    running = pids(dev.gpu)
                    need(bool(running) and all(os.getpgid(p) == server.pid for p in running),
                         f"GPU {dev.gpu} compute processes not exclusively from this server")

            ownership()
            client_argv = [
                str(args.client_python), "-B", str(args.harness_dir.resolve() / "replay_http.py"),
                "run", "--study", str(args.study.resolve()), "--workload", str(args.workload.resolve()),
                "--model", "ours1-replay", "--url", url, "--window", str(manifest["window_seconds"]),
                "--out", str(out / "http"),
            ]
            if args.smoke:
                client_argv.append("--smoke")
            client = subprocess.Popen(client_argv, env=client_env, stdout=client_log,
                                      stderr=subprocess.STDOUT)
            wait_run(client, manifest["window_seconds"] + 600, ownership)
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
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=10)
            for dev in devs:
                wait_owned_release(dev, out, server.pid)

    result, attempted, finished = audited_trace(out / "http")
    need(result["manifest"] == manifest and bool(finished), "missing comparable replay receipts")
    log_text = (out / "server.log").read_text()
    swap_aborts = log_text.count("Aborted due to the lack of CPU swap space")
    result.update(
        arm=args.mode,
        runtime=runtime,
        swap_aborts=swap_aborts,
        kv_capacity_tokens=runtime["kv_capacity_tokens"],
        attempted_inputs=len(attempted),
        finished_prompt_receipts=len(finished),
    )
    dump(out / "SINGLE.json", result)
    print(f"VANILLA_V0_PASS={args.mode}", json.dumps(result["metrics"]["all"]), flush=True)


if __name__ == "__main__":
    main()
