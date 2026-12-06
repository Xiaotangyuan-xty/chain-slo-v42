"""Compare official-user-config Anew and pinned OursNew on GPU2."""

import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import re
import resource
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen

from launch_pair import FIT, HERE, REPO, idle, pids, program_hashes, wait_run
from replay_http import audited_trace, load, need, read_json, sha
from run_threeway import ANew, GPU_UUID, KV_BYTES, OURS, RATES, WINDOW, check_anew, compare_rate, wait_for_gpu2, write


GPU = SimpleNamespace(gpu=2, gpu_uuid=GPU_UUID)


def settings(study, repo):
    prepared, _ = read_json(study / "PREPARE.json")
    profile, _ = read_json(study / "cases/r0p4_g1_A/MODEL_PROFILE.json")
    freeze, _ = read_json(repo.parent / "FREEZE.json")
    library, _ = read_json(Path(freeze["runtime"]["library_contract"]))
    env = dict(os.environ)
    env.update({k: library[k] for k in freeze["runtime"]["reuse_only"]})
    env.update(freeze["runtime"]["new_environment_variables"])
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2", PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join((str(repo), str(repo / "third_party/vllm"),
                                  prepared["sklearn_deps"], prepared["support_deps"])),
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
    )
    return profile, prepared["python"], env


def official(out, args, workload, initial):
    profile, legacy_python, env = initial
    out.mkdir()
    cwd = out / "upstream_asset_paths"
    training = cwd / "benchmarks/dataset/trace/deepresearch_training.json"
    training.parent.mkdir(parents=True)
    training.symlink_to(args.anew_repo / "traces/deepresearch_training.json")
    with socket.socket() as http, socket.socket() as predictor:
        http.bind(("127.0.0.1", 0))
        predictor.bind(("127.0.0.1", 0))
        port, pred = http.getsockname()[1], predictor.getsockname()[1]
    receipt = out / "ENGINE_CONFIG.json"
    argv = [legacy_python, "-B", str(HERE / "anew_official_entry.py"),
            str(args.anew_repo), str(receipt), GPU_UUID,
            "--host", "127.0.0.1", "--port", str(port), "--prediction-port", str(pred),
            "--model", str(args.model), "--prediction-model-path", profile["qrf_model"],
            "--prediction-tokenizer-path", profile["qrf_vectorizer"],
            # Exact serving-policy overrides from scripts/e2e/benchmark_rps.sh.
            "--scheduling-policy", "jitserve", "--enable-chunked-prefill", "True",
            "--penalty-factor", "100", "--max-num-seqs", "128", "--gmax-window", "32"]
    write(out / "SERVER_CONFIG.json", dict(argv=argv, commit=ANew, gpu_uuid=GPU_UUID,
                                          asset_path_fix=str(training), working_directory=str(cwd)))
    url = f"http://127.0.0.1:{port}"
    with open("/tmp/xuetianyou_ours1_a40_gpu2.lock", "a") as lock, \
            (out / "server.log").open("x") as sl, (out / "client.log").open("x") as cl:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle(GPU)
        server = subprocess.Popen(argv, cwd=cwd, env=env, stdout=sl, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        client = None
        try:
            end = time.monotonic() + 600
            while True:
                need(server.poll() is None and time.monotonic() < end, "official JITServe failed startup")
                try:
                    with urlopen(url + "/health", timeout=2) as response:
                        if response.status == 200 and receipt.is_file():
                            break
                except OSError:
                    pass
                time.sleep(1)
            actual, _ = read_json(receipt)
            need(actual["gate"] == "PASS" and actual["gpu_uuid"] == GPU_UUID
                 and os.getpgid(actual["pid"]) == server.pid, "official engine receipt does not bind")
            print("ANEW_OFFICIAL_ENGINE_PASS", actual, flush=True)

            def ownership():
                active = pids(2)
                need(server.poll() is None and active and all(os.getpgid(pid) == server.pid for pid in active),
                     "GPU2 is not exclusively running the owned Anew server")

            ownership()
            client = subprocess.Popen([
                sys.executable, "-B", str(HERE / "replay_http.py"), "run",
                "--study", str(args.study), "--workload", str(workload), "--model", str(args.model),
                "--url", url, "--window", str(WINDOW), "--out", str(out / "http"),
                "--anew-tokenizer", str(args.model),
            ], stdout=cl, stderr=subprocess.STDOUT)
            wait_run(client, WINDOW + 900, ownership)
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
            for _ in range(40):
                if not pids(2):
                    break
                time.sleep(.5)
            idle(GPU)
    check_anew(args.anew_repo)
    result, _, _ = audited_trace(out / "http")
    # Resource exhaustion is not silently interpreted as a normal Anew outcome.
    errors = re.findall(r"Aborted due to the lack of CPU swap space", (out / "server.log").read_text())
    need(not errors, "official Anew experienced host swap exhaustion")
    write(out / "SINGLE.json", dict(result, runtime=actual))


def receipt(out, http, manifest):
    summary, _ = read_json(out / "SINGLE.json")
    result, inputs, prompts = audited_trace(http)
    need(summary["manifest"] == result["manifest"] == manifest
         and summary["metrics"] == result["metrics"], "inconsistent fixed-workload receipt")
    roots, _ = read_json(http / "ROOTS.json")
    start, _ = read_json(http / "START.json")
    summary["policy_outcomes"] = dict(Counter(
        m["policy_outcome"] for r in roots for s in r["stages"] for m in s if "policy_outcome" in m
    ))
    return summary, roots, start, inputs, prompts


def next_attempt(group, method):
    paths = [group / method, *sorted(group.glob(f"{method}.retry-*"))]
    passed = [p for p in paths if (p / "SINGLE.json").is_file()]
    need(len(passed) <= 1, "ambiguous successful attempts")
    if passed:
        return passed[0], True
    i, out = 0, paths[0]
    while out.exists():
        i += 1
        out = group / f"{method}.retry-{i:02d}"
    return out, False


def run(args):
    need(version("vllm") == "0.34.0", "wrong OursNew runtime")
    check_anew(args.anew_repo)
    program = program_hashes(REPO / "programs")
    initial = settings(args.study, args.anew_repo)
    profile, _, _ = initial
    graph = args.anew_repo / "traces/deepresearch_training.json"
    plan = dict(ours_commit=OURS, anew_commit=ANew, vllm="0.34.0", gpu_uuid=GPU_UUID,
                trace=str(args.study), window_seconds=WINDOW, model=str(args.model),
                anew_recipe="official scripts/e2e/benchmark_rps.sh with model/ports/assets supplied",
                anew_swap_gib=8, anew_slots=128, anew_gpu_kv="automatic",
                anew_qrf=dict(repo=profile["official_predictor_repository"],
                              revision=profile["official_predictor_revision"],
                              model_sha256=sha(Path(profile["qrf_model"]).read_bytes()),
                              vectorizer_sha256=sha(Path(profile["qrf_vectorizer"]).read_bytes())),
                anew_training_graph_sha256=sha(graph.read_bytes()), ours_preemption=True,
                ours_slots=32, ours_kv_bytes=KV_BYTES, ours_eager=args.ours_eager,
                ours_program_sha256=program, fit_sha256=sha(FIT.read_bytes()),
                workloads={name: sha((args.study / "cases" / name / "WORKLOAD.json").read_bytes())
                           for name, *_ in RATES},
                harness_sha256={name: sha((HERE / name).read_bytes()) for name in (
                    "run_official_pair.py", "anew_official_entry.py", "replay_http.py", "launch_pair.py")})
    file = args.out / "PLAN.json"
    if file.is_file():
        need(read_json(file)[0] == plan, "experiment settings changed on resume")
    else:
        write(file, plan)
    rates = {}
    for idx, (name, rate, count, _) in enumerate(RATES):
        workload = args.study / "cases" / name / "WORKLOAD.json"
        _, _, manifest = load(args.study, workload, WINDOW, False)
        need(manifest["source_rate"] == rate and len(manifest["roots"]) == count, "wrong trace")
        group = args.out / name.split("_", 1)[0]
        group.mkdir(exist_ok=True)
        pair = {}
        for method in (("oursnew", "anew") if idx == 1 else ("anew", "oursnew")):
            out, done = next_attempt(group, method)
            need(program_hashes(REPO / "programs") == program, "OursNew source changed")
            check_anew(args.anew_repo)
            if not done:
                print(f"START_ARM={rate}:{method} PATH={out}", flush=True)
                wait_for_gpu2(args.out)
                if method == "anew":
                    official(out, args, workload, initial)
                else:
                    execution = [] if args.ours_eager else ["--engine-default-execution"]
                    subprocess.run([
                        sys.executable, "-B", str(HERE / "launch_pair.py"), "--gpu", "2",
                        "--gpu-uuid", GPU_UUID, "--study", str(args.study), "--workload", str(workload),
                        "--model", str(args.model), "--window", str(WINDOW), "--slots", "32",
                        "--kv-cache-bytes", str(KV_BYTES), "--out", str(out),
                        "--single-arm", "--preemption", "--ablation", "full", *execution,
                    ], check=True)
            pair[method] = receipt(out, out / ("http" if method == "anew" else "ours1/http"), manifest)
            print(f"DONE_ARM={rate}:{method}", pair[method][0]["metrics"]["all"], flush=True)
        row = compare_rate(pair)
        row["runtime"] = {k: value[0]["runtime"] for k, value in pair.items()}
        row["policy_outcomes"] = {k: value[0]["policy_outcomes"] for k, value in pair.items()}
        write(group / "PAIR.json", row)
        rates[str(rate)] = row
        write(args.out / "PROGRESS.json", rates)
    write(args.out / "OFFICIAL_PAIR_SWEEP.json", dict(gate="PASS", plan=plan, rates=rates))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "anew-repo", "model", "out"):
        p.add_argument(f"--{key}", type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--ours-eager", action="store_true", help="record an explicit eager OursNew profile")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need(hard == resource.RLIM_INFINITY or hard >= 65536, "not enough file descriptors")
    if soft != resource.RLIM_INFINITY and soft < 65536:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))

    def interrupted(sig, _frame):
        raise SystemExit(128 + sig)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
