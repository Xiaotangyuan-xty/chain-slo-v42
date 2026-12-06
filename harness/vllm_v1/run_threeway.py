"""Serial, fixed-GPU2 replay of OursNew, JITServe Anew, and upstream vLLM."""

import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from itertools import combinations
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from first_stage import WIDE_ROOTS, observations, report_group
from launch_pair import FIT, HERE, REPO, program_hashes
from replay_http import audited_trace, dump, load, need, read_json, sha, summarize


ANew = "ef3ab0c3f3cf42baa6dc3f928bee7675c2efa0c6"
OURS = "d145dff1e5eb822dd1e364096707bc5ea3971e46"
GPU_UUID = "GPU-e085e0e1-a283-82f2-325b-01981b51f984"
KV_BYTES = 17582522368
BLOCKS = KV_BYTES // 2097152
WINDOW = 1800.0
RATES = (
    ("r0p4_g1_A", .4, 720, ("anew", "vllm", "oursnew")),
    ("r0p6_g2_A", .6, 1080, ("vllm", "oursnew", "anew")),
    ("r0p8_g3_A", .8, 1440, ("oursnew", "anew", "vllm")),
)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def check_anew(repo):
    need(git(repo, "rev-parse", "HEAD") == ANew and not git(repo, "status", "--porcelain"),
         "Anew checkout no longer matches clean upstream main")


def wait_for_gpu2(out):
    """Wait for both the physical card and the cooperating run lock."""
    warned = False
    tool = ["nvidia-smi", "-i", "2"]
    csv = "--format=csv,noheader,nounits"
    with open("/tmp/xuetianyou_ours1_a40_gpu2.lock", "a") as lock:
        while True:
            need(not (out / "HOLD.json").exists(), "three-way experiment held by operator")
            uuid, memory, busy = (s.strip() for s in subprocess.check_output(
                [*tool, "--query-gpu=uuid,memory.used,utilization.gpu", csv],
                text=True, timeout=15,
            ).strip().split(","))
            need(uuid == GPU_UUID, "GPU2 UUID drifted")
            if int(memory) == 0 and int(busy) == 0:
                pids = subprocess.check_output(
                    [*tool, "--query-compute-apps=pid", csv], text=True, timeout=15,
                ).strip()
                if not pids:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        fcntl.flock(lock, fcntl.LOCK_UN)
                        if warned:
                            print("GPU2_IDLE; proceeding with exclusive arm", flush=True)
                        return
            if not warned:
                print(f"WAIT_GPU2_IDLE memory_mib={memory} busy_pct={busy}; no processes signaled",
                      flush=True)
                warned = True
            time.sleep(30)


def write(path, value):
    tmp = path.with_suffix(".tmp")
    dump(tmp, value)
    tmp.replace(path)


def legacy_bundle(study, out, anew_repo):
    bundle = out / "legacy_runtime"
    if not bundle.exists():
        bundle.mkdir()
        for source in sorted(study.glob("*.py")):
            shutil.copy2(source, bundle / source.name)
        for name in ("PREPARE.json", "AUTHORIZATION.json"):
            shutil.copy2(study / name, bundle / name)
        (bundle / "runtime_assets").symlink_to(study / "runtime_assets", target_is_directory=True)
    prepared, _ = read_json(bundle / "PREPARE.json")
    auth, _ = read_json(bundle / "AUTHORIZATION.json")
    need(Path(prepared["repo"]).resolve() == anew_repo and auth["allowed_physical_gpus"] == [2]
         and auth["gpu_uuids"] == {"2": GPU_UUID} and not auth["coexistence_allowed"],
         "legacy runtime is not the pinned exclusive GPU2 bundle")
    return bundle, prepared["python"]


def prepare_anew(study, bundle, name, out):
    if (out / "PROTOCOL.json").is_file():
        return
    out.mkdir(exist_ok=False)
    case = study / "cases" / name
    for folder in ("programs", "common_runtime", "runtime_repo"):
        shutil.copytree(case / folder, out / folder, ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
    for file in ("WORKLOAD.json", "SUITE_SPEC.json", "DEVICE_AUTHORIZATION.json"):
        shutil.copy2(case / file, out / file)
    (out / "attempts").mkdir()
    (out / "receipts").mkdir()
    profile, _ = read_json(case / "MODEL_PROFILE.json")
    protocol, _ = read_json(case / "PROTOCOL.json")
    identity, _ = read_json(case / "CASE_SPEC.json")
    need(protocol["release_commit"] == ANew and protocol["candidate_version"] == "A"
         and protocol["cutoff_seconds"] == WINDOW and protocol["resources"]["gpu_uuid"] == GPU_UUID
         and profile["cache_block_bytes"] == 2097152 and profile["CPU_swap_bytes"] == 1073741824,
         "unexpected Anew configuration")
    profile["gpu_KV_bytes"] = KV_BYTES
    profile["expected_resource_caps"]["gpu_blocks"] = BLOCKS
    profile["resources"]["num_gpu_blocks_override"] = BLOCKS
    dump(out / "MODEL_PROFILE.json", profile)
    # Preserve the original dedicated control ports; the legacy harness
    # explicitly prohibits ephemeral HTTP/predictor ports.
    protocol.update(
        B_blocks=BLOCKS, KV_fraction=BLOCKS / protocol["default_B_blocks"],
        model_profile_sha256=sha((out / "MODEL_PROFILE.json").read_bytes()),
        study_controller_root=str(bundle),
    )
    protocol["expected_resource_caps"]["gpu_blocks"] = BLOCKS
    protocol["resources"].update(num_gpu_blocks_override=BLOCKS, gpu_kv_tokens=BLOCKS * 16)
    need(protocol["client_sha256"] == sha((bundle / "replay_client.py").read_bytes()),
         "legacy replay client changed")
    dump(out / "PROTOCOL.json", protocol)
    identity.update(B_blocks=BLOCKS, model_profile_sha256=protocol["model_profile_sha256"],
                    protocol_sha256=sha((out / "PROTOCOL.json").read_bytes()))
    dump(out / "CASE_SPEC.json", identity)


def legacy_execute(case):
    # This runs in the legacy interpreter, never in the vLLM 0.34 environment.
    from audit import audit_formal, verify_audit
    from controller import execute
    from worker import reusable

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    with open("/tmp/xuetianyou_ours1_a40_gpu2.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if reusable(case, "formal"):
            verify_audit(case)
            return
        if not (case / "LAST_CONTROLLER_ATTEMPT.json").is_file():
            execute(case)
        result = audit_formal(case)
        write(case / "LAST_PASS_ATTEMPT.json", {
            "attempt": result["attempt"], "technical_gate": "PASS",
            "audit_sha256": sha((case / "AUDIT.json").read_bytes()),
        })


def jsonl(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def akey(row):
    return row["phase"], row["collection_id"], row["stage_id"], row["request_id"]


def anew_result(case, manifest, main, warmup, *, expected_blocks=BLOCKS, write_scores=True):
    audit, _ = read_json(case / "AUDIT.json")
    need(audit["gate"] == "PASS" and audit["runtime_method"] == "A", "Anew technical audit failed")
    attempt = case / "attempts" / audit["attempt"]
    runtime, _ = read_json(attempt / "COMPARISON_SUITE_RUNTIME.json")
    ready, _ = read_json(attempt / "ENGINE_READY.json")
    need(not runtime["candidate_scheduler_installed"] and runtime["schedulers"]
         and all(row["type"] == "jitserve.scheduler.slo_scheduler.SLOScheduler"
                 for row in runtime["schedulers"])
         and ready["device"]["actual_uuid"] == GPU_UUID
         and ready["resources"]["gpu_blocks"] == expected_blocks, "wrong Anew engine")
    clock, _ = read_json(attempt / "MAIN_START.json")
    origin, cutoff = clock["origin_monotonic"], clock["cutoff_monotonic"]
    need(clock["window_seconds"] == manifest["window_seconds"] and cutoff - origin == WINDOW,
         "Anew measurement window differs")
    jobs = {(phase, job["collection_id"]): (job, stages)
            for phase, work in (("main", main), ("warmup", warmup)) for job, stages in work}
    inputs, receipts = {}, {}
    native = {akey(r): r for r in jsonl(attempt / "engine_token_ids.jsonl")}
    common, _ = read_json(attempt / "common_audit_summary.json")
    final_events = {akey(r): r for r in common["requests"]}
    for item in jsonl(attempt / "DYNAMIC_REQUESTS.jsonl"):
        k = akey(item)
        job, stages = jobs[k[:2]]
        frozen = stages[k[2]][k[3]]
        value = (item["task_id"], item["prompt_sha256"], item["generation_cap"], item["replay_target_tokens"])
        need(k not in inputs and value == (job["task_id"], frozen["prompt_sha256"],
                                          frozen["generation_cap"], frozen["output_tokens"]),
             "changed Anew input receipt")
        inputs[k] = value
        if k in native:
            ids = native[k]["prompt_token_ids"]
            if ids is not None:
                receipts[k] = len(ids), sha(json.dumps(ids, separators=(",", ":")).encode())
    first = {}
    counts = Counter()
    for event in jsonl(attempt / "WINDOW_TOKEN_DELTAS.jsonl"):
        t = event["monotonic"]
        k = akey(event)
        if origin <= t < cutoff and k[0] == "main" and event["new_token_ids"]:
            first[k] = min(first.get(k, t), t)
            counts[k] += len(event["new_token_ids"])
    raw, _ = read_json(attempt / "ROOT_RESULTS.json")
    normalized = []
    seen = set()
    for row in raw:
        if row["phase"] != "main":
            continue
        cid = row["collection_id"]
        job, _ = jobs["main", cid]
        offset = job["arrival_offset_seconds"]
        need(cid not in seen and row["task_id"] == job["task_id"]
             and row["stage_widths"] == job["stage_widths"] and row["received_slo"] == job["received_slo"]
             and math.isclose(row["planned_arrival_offset_seconds"], offset, rel_tol=0, abs_tol=1e-6),
             "Anew root identity differs")
        seen.add(cid)
        planned = origin + offset
        topology = row["stage_widths"]
        complete = row["status"] == "COMPLETE" and row["end_monotonic"] < cutoff
        stage_rows = []
        for stage in row["stages"]:
            requests = []
            for request in sorted(stage["requests"], key=lambda r: r["request_id"]):
                k = akey(request)
                ids = native.get(k)
                out_tokens = counts[k]
                prompt_tokens = len(ids["prompt_token_ids"]) if ids and ids["prompt_token_ids"] else 0
                if complete:
                    # engine_token_ids.jsonl includes incremental emissions;
                    # the native final summary carries the full output count.
                    final = final_events[k]
                    need(final["finished"] and out_tokens == final["output_tokens"] == inputs[k][3]
                         and prompt_tokens == final["prompt_tokens"] > 0,
                         "complete Anew root lacks exact prompt/output evidence")
                requests.append(dict(prompt_tokens=prompt_tokens, output_tokens=out_tokens,
                                     first_token=first.get(k)))
            stage_rows.append(requests)
        normalized.append(dict(phase="main", collection_id=cid, planned=planned, topology=topology,
                               deadline=planned + row["received_slo"][2] * len(topology),
                               end=row["end_monotonic"], stages=stage_rows, domain=row["domain"],
                               status="COMPLETE" if complete else "CENSORED"))
    need(seen == set(manifest["roots"]), "Anew planned arrival set differs")
    summary = summarize(manifest, normalized, cutoff)
    summary["legacy_audit"] = str(case / "AUDIT.json")
    summary["legacy_dispatch_anchored_totals"] = audit["metrics"]
    summary["kv_capacity_tokens"] = expected_blocks * 16
    if write_scores:
        write(case / "COMMON_SCORES.json", summary)
    return summary, normalized, dict(origin=origin, cutoff=cutoff), inputs, receipts


def v1_result(out, arm, manifest, programs):
    row, _ = read_json(out / "SINGLE.json")
    config = row["runtime"]
    need(row["arm"] == arm and row["manifest"] == manifest and row["kv_capacity_tokens"] == BLOCKS * 16
         and config["device_uuid"] == GPU_UUID and config["program_sha256"] == programs
         and not config["wide_bank"] and config["proactive_preemption"] == (arm == "ours1"),
         f"wrong frozen configuration: {arm}")
    if arm == "ours1":
        need(row["ablation_engine"]["effective"]["ablation"] == "full",
             "OursNew full mode was not loaded")
    http = out / arm / "http"
    score, inputs, receipts = audited_trace(http)
    roots, _ = read_json(http / "ROOTS.json")
    start, _ = read_json(http / "START.json")
    return row, roots, start, inputs, receipts


def compare_rate(results):
    comparisons = {}
    for left, right in combinations(results, 2):
        _, lr, ls, li, lp = results[left]
        _, rr, rs, ri, rp = results[right]
        paired_inputs, paired_prompts = li.keys() & ri.keys(), lp.keys() & rp.keys()
        need(paired_inputs and all(li[k] == ri[k] for k in paired_inputs)
             and paired_prompts and all(lp[k] == rp[k] for k in paired_prompts),
             f"cross-runtime prompt/cap/length receipts differ for {left} vs {right}")
        stages = {}
        for shape in (*WIDE_ROOTS, None):
            a, b = observations(lr, ls, shape), observations(rr, rs, shape)
            if a or b:
                stages[",".join(map(str, shape)) if shape else "width_1_roots"] = report_group(a, b)
        comparisons[f"{left}_vs_{right}"] = dict(same_attempted_inputs=len(paired_inputs),
                                                 same_prompt_receipts=len(paired_prompts),
                                                 first_stage=stages)
    return dict(gate="PASS", arms={k: r[0]["metrics"] for k, r in results.items()}, pairs=comparisons)


def run(args):
    need(version("vllm") == "0.34.0", "wrong upstream vLLM environment")
    check_anew(args.anew_repo)
    programs = program_hashes(REPO / "programs")
    bundle, legacy_python = legacy_bundle(args.study, args.out, args.anew_repo)
    need(Path(legacy_python).is_file(), "legacy Python is missing")
    plan = dict(
        ours_commit=OURS, anew_commit=ANew, native_vllm="0.34.0", physical_gpu=2, gpu_uuid=GPU_UUID,
        kv_bytes=KV_BYTES, kv_tokens=BLOCKS * 16, slots=32, model=str(args.model), window_seconds=WINDOW,
        anew_cpu_swap_gib=1, program_sha256=programs, fit_sha256=sha(FIT.read_bytes()),
        workloads={n: sha((args.study / "cases" / n / "WORKLOAD.json").read_bytes()) for n, *_ in RATES},
        order={str(rate): list(order) for _, rate, _, order in RATES},
        harness_sha256={p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
        legacy_harness_sha256={p.name: sha(p.read_bytes()) for p in sorted(bundle.glob("*.py"))},
    )
    file = args.out / "PLAN.json"
    if file.exists():
        need(read_json(file)[0] == plan, "three-way run plan changed")
    else:
        write(file, plan)
    summary = {}
    for name, rate, total, order in RATES:
        group = args.out / name.split("_", 1)[0]
        group.mkdir(exist_ok=True)
        workload = args.study / "cases" / name / "WORKLOAD.json"
        main, warmup, manifest = load(args.study, workload, WINDOW, False)
        need(manifest["source_rate"] == rate and len(main) == total, "unexpected workload")
        results = {}
        for method in order:
            need(program_hashes(REPO / "programs") == programs, "OursNew sources drifted")
            out = group / method
            print(f"START_RATE_ARM={rate}:{method} PATH={out}", flush=True)
            if method == "anew":
                check_anew(args.anew_repo)
                prepare_anew(args.study, bundle, name, out)
                if not (out / "LAST_CONTROLLER_ATTEMPT.json").is_file():
                    wait_for_gpu2(args.out)
                subprocess.run([legacy_python, "-B", str(Path(__file__).resolve()), "--legacy-case", str(out)],
                               env={**os.environ, "PYTHONPATH": str(bundle)}, check=True)
                check_anew(args.anew_repo)
                results[method] = anew_result(out, manifest, main, warmup)
            else:
                mode = ["--native-single-arm"] if method == "vllm" else [
                    "--single-arm", "--preemption", "--ablation", "full",
                ]
                if not (out / "SINGLE.json").is_file():
                    attempt = out
                    i = 0
                    while attempt.exists():
                        i += 1
                        attempt = group / f"{method}.retry-{i:02d}"
                    existing = list(group.glob(f"{method}.retry-*/SINGLE.json"))
                    need(len(existing) <= 1, "ambiguous completed vLLM attempts")
                    out = existing[0].parent if existing else attempt
                    if not existing:
                        wait_for_gpu2(args.out)
                        subprocess.run([
                            sys.executable, "-B", str(HERE / "launch_pair.py"), "--gpu", "2",
                            "--gpu-uuid", GPU_UUID, "--study", str(args.study), "--workload", str(workload),
                            "--model", str(args.model), "--window", str(WINDOW), "--slots", "32",
                            "--kv-cache-bytes", str(KV_BYTES), "--out", str(out), *mode,
                        ], check=True)
                results[method] = v1_result(out, "native" if method == "vllm" else "ours1", manifest, programs)
            print(f"DONE_RATE_ARM={rate}:{method} " + json.dumps(results[method][0]["metrics"]["all"]),
                  flush=True)
        summary[str(rate)] = compare_rate(results)
        write(group / "THREE_WAY.json", summary[str(rate)])
        write(args.out / "PROGRESS.json", summary)
    write(args.out / "THREE_WAY_SWEEP.json", dict(gate="PASS", plan=plan, rates=summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "anew-repo", "model", "out", "legacy-case"):
        p.add_argument(f"--{name}", type=lambda path: Path(path).resolve())
    args = p.parse_args()
    if args.legacy_case:
        legacy_execute(args.legacy_case)
        return
    if not all((args.study, args.anew_repo, args.model, args.out)):
        p.error("--study, --anew-repo, --model and --out are required")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
