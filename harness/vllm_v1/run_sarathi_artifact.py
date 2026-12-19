"""Run one published Sarathi-style arm with the frozen replay on Slurm A800."""

import argparse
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

from launch_pair import idle, pids, wait_owned_release, wait_run
from replay_http import audited_trace, dump, load, need, read_json, sha
from sarathi_artifact_entry import ARTIFACT_COMMIT, METHOD, RECIPE, RECIPE_ARGS


HERE = Path(__file__).resolve().parent
UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def parse_gpus(raw, tp):
    uuids = tuple(raw.strip().split(","))
    need(len(uuids) == tp and len(set(uuids)) == tp and all(UUID.fullmatch(u) for u in uuids),
         "Slurm's ordered GPU allocation must match tensor parallel size")
    return uuids


def allocation(tp):
    need(os.environ.get("SLURM_JOB_ID", "").isdecimal() and bool(os.environ.get("CUDA_VISIBLE_DEVICES")),
         "run inside a GPU Slurm allocation")
    return parse_gpus(subprocess.check_output(["slurm-gpu-uuids"], text=True), tp)


def check_artifact(repo):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), *args],
                                       text=True).strip()

    need(git("rev-parse", "HEAD") == ARTIFACT_COMMIT, "unexpected JITServe artifact revision")
    need(not git("status", "--porcelain"), "JITServe artifact has local edits or untracked files")


def engine_argv(repo, receipt, uuids, model, port, *, chunked_prefill, max_model_len):
    recipe_args = list(RECIPE_ARGS)
    recipe_args[recipe_args.index("True")] = "True" if chunked_prefill else "False"
    # The pinned vLLM rejects max_num_batched_tokens < max_model_len when
    # chunked prefill is disabled. Keep Sarathi/JITServe at 512, while the
    # FCFS arm uses the required context-sized scheduler limit.
    batch_tokens = 512 if chunked_prefill else max_model_len
    recipe_args += ["--max-num-batched-tokens", str(batch_tokens)]
    argv = [
        str(repo / ".venv/bin/python"), "-B", str(HERE / "sarathi_artifact_entry.py"),
        str(repo), str(receipt), ",".join(uuids),
        "--host", "127.0.0.1", "--port", str(port), "--model", str(model),
        *recipe_args, "--tensor-parallel-size", str(len(uuids)),
    ]
    if len(uuids) > 1:
        argv += ["--distributed-executor-backend", "mp", "--disable-custom-all-reduce"]
    return argv


def jitserve_argv(repo, receipt, uuids, model, port, prediction_port, assets):
    predictor = assets / "qrf_model/0_qrf_lmsys_chat_llama3_8b.pkl"
    vectorizer = assets / "qrf_vectorizer/0_qrf_lmsys_chat_llama3_8b.pkl"
    need(predictor.is_file() and vectorizer.is_file(), "missing official JITServe QRF assets")
    tp_multi = len(uuids) > 1
    entry = "sarathi_artifact_entry.py" if tp_multi else "anew_official_entry.py"
    argv = [
        str(repo / ".venv/bin/python"), "-B", str(HERE / entry),
        str(repo), str(receipt), ",".join(uuids),
        "--host", "127.0.0.1", "--port", str(port), "--prediction-port", str(prediction_port),
        "--model", str(model), "--prediction-model-path", str(predictor),
        "--prediction-tokenizer-path", str(vectorizer),
        "--scheduling-policy", "jitserve", "--enable-chunked-prefill", "True",
        "--max-num-seqs", "128", "--penalty-factor", "100", "--gmax-window", "32",
    ]
    if tp_multi:
        argv += ["--tensor-parallel-size", str(len(uuids)), "--distributed-executor-backend", "mp",
                 "--disable-custom-all-reduce"]
    return argv, dict(predictor_sha256=sha(predictor.read_bytes()), vectorizer_sha256=sha(vectorizer.read_bytes()))


def probe_reference(path, manifest):
    reference, _ = read_json(path)
    need(reference["gate"] == "PASS" and reference["manifest"] == manifest,
         f"reference is unaudited or used a different frozen workload: {path}")


def launch(args, uuids, manifest):
    out, repo = args.out, args.artifact
    jitserve = args.jitserve_assets is not None
    chunked_prefill = True if jitserve else args.baseline_mode == "sarathi"
    method = (
        "jitserve-native" if jitserve
        else "sarathi-style-jitserve-artifact" if args.baseline_mode == "sarathi"
        else "vllm-fcfs-artifact"
    )
    recipe = (
        "scripts/e2e/benchmark_rps.sh:jitserve" if jitserve
        else "scripts/e2e/benchmark_rps.sh:sarathi-style" if args.baseline_mode == "sarathi"
        else "scripts/e2e/benchmark_rps.sh:vllm"
    )
    graph = out / "upstream_asset_paths/benchmarks/dataset/trace/deepresearch_training.json"
    graph.parent.mkdir(parents=True)
    graph.symlink_to(repo / "traces/deepresearch_training.json")
    cwd = out / "upstream_asset_paths"
    receipt = out / "ENGINE_CONFIG.json"

    with socket.socket() as listener, socket.socket() as predictor:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        predictor.bind(("127.0.0.1", 0))
        prediction_port = predictor.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    assets = None
    if jitserve:
        argv, assets = jitserve_argv(repo, receipt, uuids, args.model, port,
                                    prediction_port, args.jitserve_assets)
    else:
        argv = engine_argv(repo, receipt, uuids, args.model, port,
                           chunked_prefill=chunked_prefill,
                           max_model_len=args.max_model_len)
    argv.extend(["--max-model-len", str(args.max_model_len)])
    dump(out / "SERVER_CONFIG.json", dict(
        arm=method, argv=argv, gpu_uuids=uuids, recipe=recipe, artifact_commit=ARTIFACT_COMMIT,
        manifest=manifest, reference_files=[str(path) for path in args.reference],
        hf_overlay=str(args.hf_overlay) if args.hf_overlay is not None else None,
        jitserve_assets=assets, baseline_mode=None if jitserve else args.baseline_mode,
        recipe_sha256=sha((repo / recipe.split(":")[0]).read_bytes()),
        replay_sha256=sha((HERE / "replay_http.py").read_bytes()),
    ))

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", VLLM_HOST_IP="127.0.0.1")
    env.pop("RAY_ADDRESS", None)
    env.pop("VLLM_USE_V1", None)
    env.pop("SARATHI_ARTIFACT_HF_OVERLAY", None)
    env.pop("SARATHI_ARTIFACT_JITSERVE_TP2", None)
    if args.smoke:
        env["REPLAY_ALLOW_SMOKE_INCOMPLETE"] = "1"
    else:
        env.pop("REPLAY_ALLOW_SMOKE_INCOMPLETE", None)
    env["SARATHI_ARTIFACT_MAX_MODEL_LEN"] = str(args.max_model_len)
    env["SARATHI_ARTIFACT_BASELINE_MODE"] = args.baseline_mode
    if jitserve and len(uuids) > 1:
        env["SARATHI_ARTIFACT_JITSERVE_TP2"] = "1"
    if len(uuids) > 1:
        # The replay entrypoint verifies UUIDs with cuInit before vLLM forks.
        # PyTorch's own initialization check cannot see that driver call.
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    for key, leaf in (("HF_HOME", "hf"), ("XDG_CACHE_HOME", "xdg"), ("VLLM_CACHE_ROOT", "vllm"),
                      ("TRITON_CACHE_DIR", "triton"), ("TMPDIR", "tmp")):
        directory = out / "cache" / leaf
        directory.mkdir(parents=True)
        env[key] = str(directory)
    client_env = dict(env)
    client_env.pop("PYTHONPATH", None)
    server_paths = [str(repo), str(repo / "third_party/vllm")]
    if args.hf_overlay is not None:
        server_paths.append(str(args.hf_overlay))
        env["SARATHI_ARTIFACT_HF_OVERLAY"] = str(args.hf_overlay)
    env["PYTHONPATH"] = os.pathsep.join(server_paths)
    devices = [SimpleNamespace(gpu=u, gpu_uuid=u) for u in uuids]

    with ExitStack() as stack:
        for dev in sorted(devices, key=lambda d: d.gpu_uuid):
            fd = os.open(f"/tmp/xty_ours1_{dev.gpu_uuid}.lock",
                         os.O_CREAT | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
            stack.callback(os.close, fd)
            lock_stat = os.fstat(fd)
            need(stat.S_ISREG(lock_stat.st_mode) and lock_stat.st_uid == os.getuid(),
                 "GPU lock is not owned by the current user")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            idle(dev)
        server_log = stack.enter_context((out / "server.log").open("x"))
        client_log = stack.enter_context((out / "client.log").open("x"))
        server = subprocess.Popen(argv, cwd=cwd, env=env, stdout=server_log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        client = None
        try:
            deadline = time.monotonic() + 600
            while True:
                need(server.poll() is None and time.monotonic() < deadline,
                     "artifact failed startup; inspect server.log")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200 and receipt.is_file():
                            break
                except OSError:
                    pass
                time.sleep(1)
            runtime, _ = read_json(receipt)
            expected_arm = (
                "jitserve-native" if jitserve else
                "sarathi-style-jitserve-artifact"
                if args.baseline_mode == "sarathi" else
                "vllm-fcfs-artifact"
            )
            valid_profile = (
                runtime["arm"] == expected_arm
                and runtime["gpu_uuids"] == list(uuids)
                and runtime.get("tensor_parallel_size") == len(uuids)
            )
            # The published entrypoint may replace the initial Python process
            # while keeping the same process group. GPU ownership and the
            # receipt's UUIDs are the authoritative identity checks here.
            need(runtime["gate"] == "PASS" and valid_profile,
                 "engine receipt is not from the assigned artifact server")

            def ownership():
                need(server.poll() is None, "artifact server stopped during replay")
                for dev in devices:
                    running = pids(dev.gpu)
                    need(bool(running) and all(os.getpgid(pid) == server.pid for pid in running),
                         "an assigned GPU is not exclusively running this artifact server")

            ownership()
            print(method, "ARTIFACT_ENGINE_PASS", json.dumps(runtime), flush=True)
            client_argv = [
                sys.executable, "-B", str(HERE / "replay_http.py"), "run",
                "--study", str(args.study), "--workload", str(args.workload),
                "--model", str(args.model), "--anew-tokenizer", str(args.model), "--url", url,
                "--window", str(manifest["window_seconds"]), "--out", str(out / "http"),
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
            for index, dev in enumerate(devices):
                directory = out / f"gpu-{index}"
                directory.mkdir()
                wait_owned_release(dev, directory, server.pid)

    check_artifact(repo)
    result, attempted, finished = audited_trace(out / "http")
    need(result["manifest"] == manifest and bool(finished), "missing comparable frozen replay receipts")
    need("Aborted due to the lack of CPU swap space" not in (out / "server.log").read_text(),
         "artifact ran out of host swap")
    roots, _ = read_json(out / "http/ROOTS.json")
    need(jitserve or not any(member.get("policy_outcome") == "admission_drop"
                 for root in roots for stage in root["stages"] for member in stage),
         "FCFS replay unexpectedly used admission dropping")
    result.update(
        arm=method, artifact_commit=ARTIFACT_COMMIT, runtime=runtime, swap_aborts=0,
        kv_capacity_tokens=runtime["gpu_blocks"] * runtime["block_size"],
        attempted_inputs=len(attempted), finished_prompt_receipts=len(finished),
    )
    dump(out / "SINGLE.json", result)
    print(method, "ARTIFACT_PASS", json.dumps(result["metrics"]["all"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifact", "study", "workload", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--baseline-mode", choices=("sarathi", "vllm"), default="sarathi",
                        help="FCFS baseline variant when official JITServe assets are omitted")
    parser.add_argument("--window", type=float, help="omit to use the entire frozen window")
    parser.add_argument("--max-model-len", type=int,
                        help="context limit, inferred from the model family when omitted")
    parser.add_argument("--smoke", action="store_true", help="test one workflow per shape; no goodput")
    parser.add_argument("--hf-overlay", type=Path,
                        help="isolated Transformers 4.51.3/Tokenizers 0.21.4 for Qwen3 MoE")
    parser.add_argument("--jitserve-assets", type=Path,
                        help="run official JITServe instead of FCFS, with Llama-8B QRF assets")
    parser.add_argument("--reference", type=Path, action="append", default=[],
                        help="require a paired arm's audited SINGLE.json to have the same manifest")
    args = parser.parse_args()
    for name in ("artifact", "study", "workload", "model", "out"):
        setattr(args, name, getattr(args, name).resolve())
    need((args.model / "config.json").is_file(), "use a local model directory")
    if args.max_model_len is None:
        args.max_model_len = (
            12288 if args.model.name in ("Qwen2.5-14B-Instruct", "Qwen2.5-32B-Instruct",
                                         "Qwen3-30B-A3B")
            else 8192
        )
    need(args.max_model_len > 0, "max-model-len must be positive")
    if args.jitserve_assets is not None:
        need((args.tp == 1 and args.hf_overlay is None and args.model.name == "llama3.1-8")
             or (args.tp == 2 and args.hf_overlay is not None and args.model.name == "Qwen3-30B-A3B")
             or (args.tp == 2 and args.hf_overlay is None and args.model.name == "Qwen2.5-14B-Instruct")
             or (args.tp == 2 and args.hf_overlay is None and args.model.name == "Qwen2.5-32B-Instruct")
             or (args.tp == 4 and args.hf_overlay is None and args.model.name == "Llama-3.1-70B-Instruct"),
             "unsupported model/TP combination for official predictor recipe")
        args.jitserve_assets = args.jitserve_assets.resolve()
    if args.hf_overlay is not None:
        config, _ = read_json(args.model / "config.json")
        args.hf_overlay = args.hf_overlay.resolve()
        need(config.get("model_type") == "qwen3_moe"
             and all((args.hf_overlay / package / "__init__.py").is_file()
                     for package in ("transformers", "tokenizers")),
             "the compatibility overlay is only for Qwen3 MoE and must contain both packages")
    need((args.artifact / ".venv/bin/python").is_file(), "artifact venv is missing")
    check_artifact(args.artifact)
    uuids = allocation(args.tp)
    _, _, manifest = load(args.study, args.workload, args.window, args.smoke)
    for path in args.reference:
        probe_reference(path, manifest)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need(hard == resource.RLIM_INFINITY or hard >= 65536, "insufficient hard descriptor limit")
    if soft != resource.RLIM_INFINITY and soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for signal_num in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signal_num, interrupted)
    args.out.mkdir(exist_ok=False)
    launch(args, uuids, manifest)


if __name__ == "__main__":
    main()
