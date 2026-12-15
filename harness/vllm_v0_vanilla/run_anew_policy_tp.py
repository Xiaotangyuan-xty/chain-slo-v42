"""Exclusive-GPU launcher & auditor for Autellix (LAS) and LTR (SJF+QRF) on TP=1/2/4."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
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
    ap.add_argument("--policy", choices=("autellix", "ltr"), required=True)
    ap.add_argument("--gpu-uuids", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--artifact", type=Path, required=True)
    ap.add_argument("--jitserve-assets", type=Path, required=True)
    ap.add_argument("--client-python", type=Path, required=True)
    ap.add_argument("--harness-dir", type=Path, required=True)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--workload", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=float, required=True)
    ap.add_argument("--hf-overlay", type=Path, default=None)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.harness_dir.resolve()))
    from launch_pair import idle, pids, wait_owned_release, wait_run
    from replay_http import audited_trace, dump, load, need, read_json

    uuids = tuple(u.strip() for u in args.gpu_uuids.split(",") if u.strip())
    need(len(uuids) == args.tp and len(set(uuids)) == args.tp,
         f"expected {args.tp} distinct GPU UUIDs, got {uuids}")
    devs = [SimpleNamespace(gpu=u, gpu_uuid=u) for u in uuids]

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need(hard == resource.RLIM_INFINITY or hard >= 65536, "insufficient NOFILE hard limit")
    if soft != resource.RLIM_INFINITY and soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))

    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    repo = args.artifact.resolve()
    _, _, manifest = load(args.study.resolve(), args.workload.resolve(), args.window, args.smoke)

    # Mirror upstream relative trace asset path expected by jitserve/server.py
    graph = out / "upstream_asset_paths/benchmarks/dataset/trace/deepresearch_training.json"
    graph.parent.mkdir(parents=True)
    graph.symlink_to(repo / "traces/deepresearch_training.json")
    cwd = out / "upstream_asset_paths"

    with socket.socket() as s1, socket.socket() as s2:
        s1.bind(("127.0.0.1", 0))
        port = s1.getsockname()[1]
        s2.bind(("127.0.0.1", 0))
        pred_port = s2.getsockname()[1]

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

    for key, leaf in (
        ("HF_HOME", "hf"),
        ("XDG_CACHE_HOME", "xdg"),
        ("VLLM_CACHE_ROOT", "vllm"),
        ("TRITON_CACHE_DIR", "triton"),
    ):
        d = out / "cache" / leaf
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)

    server_env = dict(env)
    py_paths = [str(repo), str(repo / "third_party/vllm")]
    if args.hf_overlay is not None:
        ov = str(args.hf_overlay.resolve())
        py_paths.insert(0, ov)
        server_env["ANEW_POLICY_HF_OVERLAY"] = ov
    else:
        server_env.pop("ANEW_POLICY_HF_OVERLAY", None)
    server_env["PYTHONPATH"] = os.pathsep.join(py_paths)

    client_env = dict(env)
    client_env.pop("PYTHONPATH", None)
    client_env.pop("ANEW_POLICY_HF_OVERLAY", None)

    argv = [
        str(repo / ".venv/bin/python"), "-B", str(here / "anew_policy_entry_tp.py"),
        str(repo), str(receipt_path), ",".join(uuids), args.policy,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model", str(args.model.resolve()),
        "--scheduling-policy", args.policy,
        "--enable-chunked-prefill", "True",
        "--max-num-seqs", "128",
        "--swap-space", "8",
        "--disable-log-requests",
        "--tensor-parallel-size", str(args.tp),
    ]
    if args.policy == "ltr":
        predictor = args.jitserve_assets.resolve() / "qrf_model/0_qrf_lmsys_chat_llama3_8b.pkl"
        vectorizer = args.jitserve_assets.resolve() / "qrf_vectorizer/0_qrf_lmsys_chat_llama3_8b.pkl"
        need(predictor.is_file() and vectorizer.is_file(), "missing official JITServe QRF assets")
        argv += [
            "--prediction-port", str(pred_port),
            "--prediction-model-path", str(predictor),
            "--prediction-tokenizer-path", str(vectorizer),
        ]
    if args.tp > 1:
        argv += ["--distributed-executor-backend", "mp", "--disable-custom-all-reduce"]

    dump(out / "SERVER_CONFIG.json", dict(
        arm=args.policy, argv=argv, gpu_uuid=uuids[0], gpu_uuids=list(uuids),
        tensor_parallel_size=args.tp, manifest=manifest,
        hf_overlay=str(args.hf_overlay.resolve()) if args.hf_overlay else None,
    ))

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)

    with ExitStack() as stack:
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
        server = subprocess.Popen(argv, cwd=str(cwd), env=server_env, stdout=server_log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        client = None
        try:
            deadline = time.monotonic() + float(args.startup_timeout)
            while True:
                need(server.poll() is None and time.monotonic() < deadline,
                     f"{args.policy} server failed to become ready; inspect server.log")
                if receipt_path.is_file():
                    try:
                        with urlopen(url + "/health", timeout=2) as resp:
                            if resp.status == 200:
                                break
                    except OSError:
                        pass
                time.sleep(1.0)

            runtime, _ = read_json(receipt_path)
            need(runtime["gate"] == "PASS" and runtime["arm"] == args.policy
                 and runtime.get("tensor_parallel_size") == args.tp
                 and runtime.get("gpu_uuids") == list(uuids),
                 f"invalid {args.policy} engine receipt")
            print(f"ANEW_ENGINE_PASS={args.policy}", json.dumps(runtime), flush=True)

            def ownership():
                need(server.poll() is None, f"{args.policy} server stopped during replay")
                for dev in devs:
                    running = pids(dev.gpu)
                    need(bool(running) and all(os.getpgid(p) == server.pid for p in running),
                         f"GPU {dev.gpu} compute processes not exclusively from this server")

            ownership()
            client_argv = [
                str(args.client_python), "-B", str(args.harness_dir.resolve() / "replay_http.py"),
                "run", "--study", str(args.study.resolve()), "--workload", str(args.workload.resolve()),
                "--model", str(args.model.resolve()),
                "--url", url, "--window", str(manifest["window_seconds"]),
                "--out", str(out / "http"),
                "--anew-tokenizer", str(args.model.resolve()),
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
    roots, _ = read_json(out / "http/ROOTS.json")
    policy_outcomes = dict(Counter(
        m["policy_outcome"] for r in roots for s in r["stages"] for m in s if "policy_outcome" in m
    ))
    swap_aborts = len(re.findall(r"Aborted due to the lack of CPU swap space", (out / "server.log").read_text()))
    result.update(
        arm=args.policy,
        runtime=runtime,
        policy_outcomes=policy_outcomes,
        swap_aborts=swap_aborts,
        kv_capacity_tokens=runtime["kv_capacity_tokens"],
        attempted_inputs=len(attempted),
        finished_prompt_receipts=len(finished),
    )
    dump(out / "SINGLE.json", result)
    print(f"ANEW_PASS={args.policy}", json.dumps(result["metrics"]["all"]), flush=True)


if __name__ == "__main__":
    main()
