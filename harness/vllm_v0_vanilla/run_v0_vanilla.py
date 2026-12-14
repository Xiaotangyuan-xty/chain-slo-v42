"""Exclusive-GPU launcher & auditor for Vanilla vLLM V0 (native_v0 / ours_v0) replays."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import resource
import signal
import socket
import stat
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("native_v0", "ours_v0"), required=True)
    ap.add_argument("--gpu-uuid", required=True)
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
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.harness_dir.resolve()))
    from launch_pair import idle, pids, wait_owned_release, wait_run
    from replay_http import audited_trace, dump, load, need, read_json

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need(hard == resource.RLIM_INFINITY or hard >= 65536, "insufficient NOFILE hard limit")
    if soft != resource.RLIM_INFINITY and soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))

    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    dev = SimpleNamespace(gpu=args.gpu_uuid, gpu_uuid=args.gpu_uuid)
    _, _, manifest = load(args.study.resolve(), args.workload.resolve(), args.window, args.smoke)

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
    import shutil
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
    server_env["PYTHONPATH"] = os.pathsep.join([
        str(args.vanilla_vllm_pkg.resolve()),
        str(here),
        str(args.programs_dir.resolve()),
    ])
    client_env = dict(env)
    client_env.pop("PYTHONPATH", None)

    argv = [
        str(args.v0_python), "-B", str(here / "v0_entry.py"),
        args.mode, str(receipt_path), args.gpu_uuid,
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
    ]
    dump(out / "SERVER_CONFIG.json", dict(
        arm=args.mode, argv=argv, gpu_uuid=args.gpu_uuid, manifest=manifest,
        expected_vllm_root=str(args.expected_vllm_root.resolve()),
    ))

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)

    with ExitStack() as stack:
        stack.callback(shutil.rmtree, ipc_tmp, True)
        fd = os.open(f"/tmp/xty_ours1_{args.gpu_uuid}.lock",
                     os.O_CREAT | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
        stack.callback(os.close, fd)
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid(), "foreign GPU lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle(dev)

        server_log = stack.enter_context((out / "server.log").open("x"))
        client_log = stack.enter_context((out / "client.log").open("x"))
        server = subprocess.Popen(argv, env=server_env, stdout=server_log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        client = None
        try:
            deadline = time.monotonic() + 300
            while True:
                need(server.poll() is None and time.monotonic() < deadline,
                     "vanilla V0 server failed to become ready; inspect server.log")
                try:
                    with urlopen(url + "/health", timeout=2) as resp:
                        if resp.status == 200 and receipt_path.is_file():
                            break
                except OSError:
                    pass
                time.sleep(0.8)

            runtime, _ = read_json(receipt_path)
            need(runtime["gate"] == "PASS" and runtime["arm"] == args.mode
                 and runtime.get("multiprocess_frontend") is True
                 and runtime.get("frontend_pid") == server.pid
                 and runtime.get("engine_pid") != server.pid
                 and not runtime["jitserve_loaded"],
                 "invalid vanilla V0 engine receipt")
            print(f"VANILLA_V0_ENGINE_PASS={args.mode}", json.dumps(runtime), flush=True)

            def ownership():
                need(server.poll() is None, "vanilla V0 server stopped during replay")
                running = pids(dev.gpu)
                need(bool(running) and all(os.getpgid(p) == server.pid for p in running),
                     "GPU compute processes not exclusively from this server")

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
                server.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=10)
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
