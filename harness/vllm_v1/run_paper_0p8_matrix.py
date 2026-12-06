"""Run same-engine vLLM 0.34.0 V1 baselines (0.4/0.6/0.8) and 6ef74bc 0.8 ablations across GPU0/1/2."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime
import fcntl
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

from importlib.metadata import version

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from launch_pair import FIT, nv, pids, program_hashes, verify_engine_config
from replay_http import dump, load, need, read_json, sha
from run_ablation_sweep import paired_report

STUDY = Path(
    "/mnt/sda1/xuetianyou-a40/agent-dispatch-experiments/idea1_continuity/"
    "idea3_full_jitserve_compare_20261027T121314Z_v1/stage112b_gpu2_mix304030_20261203_v1"
)
MODEL = Path("/mnt/sda1/Meta-Llama-3.1-8B-Instruct")
REF_6EF74BC = Path("/mnt/sda1/taig/oursnew-gpu2-c01-6ef74bc.7bwbKLSa/results")

GPU_UUIDS = {
    0: "GPU-ff8c7d5c-f75c-26e1-43de-b40ca283f938",
    1: "GPU-f5874940-7f3b-ad3e-b810-bc7dda423d1a",
    2: "GPU-e085e0e1-a283-82f2-325b-01981b51f984",
}

KV_BYTES_217K = 28521267200  # 13,600 blocks * 16 tokens = 217,600 tokens
KV_TOKENS_217K = 217600
KV_BYTES_197K = 25815982080  # 12,310 blocks * 16 tokens = 196,960 tokens (matches official Anew)
KV_TOKENS_197K = 196960


@dataclass(frozen=True)
class ArmSpec:
    name: str
    kind: str  # "native" or "ours1"
    case: str
    rate_tag: str  # "r0p4", "r0p6", "r0p8"
    ablation: str | None = None
    tuning: str | None = None
    kv_bytes: int = KV_BYTES_217K
    kv_tokens: int = KV_TOKENS_217K


QUEUES: dict[int, tuple[ArmSpec, ...]] = {
    0: (
        ArmSpec("native_r0p4", "native", "r0p4_g1_A", "r0p4"),
        ArmSpec("full_gpu0", "ours1", "r0p8_g3_A", "r0p8", "full", "zombie_fast"),
        ArmSpec("no_preemption", "ours1", "r0p8_g3_A", "r0p8", "no_preemption", "zombie_fast"),
        ArmSpec("no_zombie_only", "ours1", "r0p8_g3_A", "r0p8", "full", "fast"),
        ArmSpec("fixed_decode", "ours1", "r0p8_g3_A", "r0p8", "fixed_decode", "zombie_fast"),
        ArmSpec("masked_topo_50", "ours1", "r0p8_g3_A", "r0p8", "masked_topo_50", "zombie_fast"),
    ),
    1: (
        ArmSpec("native_r0p6", "native", "r0p6_g2_A", "r0p6"),
        ArmSpec("full_gpu1", "ours1", "r0p8_g3_A", "r0p8", "full", "zombie_fast"),
        ArmSpec("no_cohort_packing", "ours1", "r0p8_g3_A", "r0p8", "no_cohort_packing", "zombie_fast"),
        ArmSpec("no_fast_track", "ours1", "r0p8_g3_A", "r0p8", "no_fast_track", "zombie_fast"),
        ArmSpec("no_handoff", "ours1", "r0p8_g3_A", "r0p8", "no_handoff", "zombie_fast"),
        ArmSpec("no_standby_refill", "ours1", "r0p8_g3_A", "r0p8", "no_standby_refill", "zombie_fast"),
    ),
    2: (
        ArmSpec("native_r0p8", "native", "r0p8_g3_A", "r0p8"),
        ArmSpec("no_future_work", "ours1", "r0p8_g3_A", "r0p8", "no_future_work", "zombie_fast"),
        ArmSpec("no_future_credit", "ours1", "r0p8_g3_A", "r0p8", "no_future_credit", "zombie_fast"),
        ArmSpec("no_future_critical", "ours1", "r0p8_g3_A", "r0p8", "no_future_critical", "zombie_fast"),
        ArmSpec("unit_reward", "ours1", "r0p8_g3_A", "r0p8", "unit_reward", "zombie_fast"),
        ArmSpec("matched_kv_197k", "ours1", "r0p8_g3_A", "r0p8", "full", "zombie_fast",
                KV_BYTES_197K, KV_TOKENS_197K),
    ),
}


def say(*parts):
    print(datetime.datetime.now(datetime.timezone.utc).isoformat(), *parts, flush=True)


def atomic_write(path: Path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    dump(tmp, payload)
    tmp.replace(path)


def wait_ready(gpu: int, uuid: str, *, max_temp: int = 50, timeout: float = 300.0) -> int:
    until = time.monotonic() + timeout
    while True:
        got_uuid, mem, util, temp = (
            v.strip()
            for v in nv(gpu, "--query-gpu=uuid,memory.used,utilization.gpu,temperature.gpu").split(",")
        )
        need(got_uuid == uuid, f"GPU{gpu} UUID mismatch: {got_uuid} != {uuid}")
        if int(mem) == 0 and not pids(gpu) and int(util) == 0 and int(temp) <= max_temp:
            return int(temp)
        need(time.monotonic() < until, f"GPU{gpu} not idle/cool within {timeout}s (mem={mem}, util={util}, temp={temp})")
        time.sleep(3)


def build_cmd(gpu: int, uuid: str, spec: ArmSpec, arm_dir: Path, workload: Path) -> list[str]:
    cmd = [
        sys.executable, "-B", "-u", str(HERE / "launch_pair.py"),
        "--gpu", str(gpu), "--gpu-uuid", uuid,
        "--study", str(STUDY), "--workload", str(workload), "--model", str(MODEL),
        "--out", str(arm_dir), "--window", "1800", "--slots", "128",
        "--kv-cache-bytes", str(spec.kv_bytes), "--engine-default-execution",
    ]
    if spec.kind == "native":
        cmd.append("--native-single-arm")
    else:
        cmd.extend([
            "--single-arm", "--preemption",
            "--ablation", spec.ablation,
            "--tuning", spec.tuning,
            "--ablation-matrix",
        ])
    return cmd


def run_or_reuse_arm(gpu: int, uuid: str, spec: ArmSpec, out_dir: Path,
                     expected_programs: dict[str, str], fit_sha: str) -> tuple[dict, Path]:
    arm_dir = out_dir / spec.name
    workload = STUDY / "cases" / spec.case / "WORKLOAD.json"
    single_path = arm_dir / "SINGLE.json"

    if single_path.is_file():
        row, _ = read_json(single_path)
        if row.get("gate") == "PASS":
            say("REUSE_PASS", f"gpu{gpu}", spec.name, row["metrics"]["all"])
            return row, arm_dir

    if arm_dir.exists():
        i = 1
        while (out_dir / f"{spec.name}.retry-{i:02d}").exists():
            i += 1
        arm_dir = out_dir / f"{spec.name}.retry-{i:02d}"

    temp = wait_ready(gpu, uuid)
    cmd = build_cmd(gpu, uuid, spec, arm_dir, workload)
    say("START_ARM", f"gpu{gpu}", spec.name, "temp_c", temp, "kv_tokens", spec.kv_tokens)
    launcher_log = out_dir / f"{arm_dir.name}.launcher.log"
    engine_log = arm_dir / spec.kind / "server.log"
    startup_ok = False
    with launcher_log.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 650
            while proc.poll() is None:
                if engine_log.exists():
                    m = re.search(r"GPU KV cache size: ([0-9,]+) tokens",
                                  engine_log.read_text(errors="replace"))
                    if m:
                        kv = int(m[1].replace(",", ""))
                        need(kv == spec.kv_tokens,
                             f"{spec.name}: effective KV {kv} != expected {spec.kv_tokens}")
                        atomic_write(arm_dir / "KV_STARTUP.json",
                                     dict(kv_tokens=kv, gpu=gpu, gpu_start_c=temp, command=cmd))
                        startup_ok = True
                        say("KV_STARTUP_PASS", f"gpu{gpu}", spec.name, kv)
                        break
                need(time.monotonic() < deadline, f"{spec.name}: KV startup receipt timed out")
                time.sleep(0.5)
            rc = proc.wait(timeout=2600)
            need(rc == 0 and startup_ok, f"{spec.name}: exit={rc}, see {launcher_log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=100)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=20)

    row, _ = read_json(arm_dir / "SINGLE.json")
    cfg = row["runtime"]
    release, _ = read_json(arm_dir / spec.kind / "GPU_RELEASE.json")
    need(row["gate"] == "PASS" and row["arm"] == spec.kind, f"{spec.name}: gate/arm audit failed")
    need(row["kv_capacity_tokens"] == spec.kv_tokens, f"{spec.name}: KV token audit mismatch")
    need(cfg["device"] == gpu and cfg["device_uuid"] == uuid, f"{spec.name}: device mismatch")
    need(cfg["program_sha256"] == expected_programs, f"{spec.name}: program snapshot drifted")
    need(release["owned_compute_released"] and release["idle_for_next_arm"],
         f"{spec.name}: GPU release audit failed")
    if spec.kind == "ours1":
        engine = verify_engine_config(arm_dir / "ours1", cfg, fit_sha)
        need(row["ablation_engine"] == engine, f"{spec.name}: ablation engine receipt drift")
        need(cfg["ablation"] == spec.ablation and cfg["tuning"] == spec.tuning,
             f"{spec.name}: ablation/tuning mismatch")
    return row, arm_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True, type=int, choices=(0, 1, 2))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    gpu = args.gpu
    uuid = GPU_UUIDS[gpu]
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / f"queue_gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(version("vllm") == "0.34.0", "wrong vLLM version")
        expected_programs = program_hashes(REPO / "programs")
        fit_sha = sha(FIT.read_bytes())
        queue = QUEUES[gpu]

        plan = dict(
            gpu=gpu, gpu_uuid=uuid, vllm=version("vllm"),
            fit_sha256=fit_sha, program_sha256=expected_programs,
            arms=[spec.__dict__ for spec in queue],
        )
        atomic_write(out_dir / f"PLAN_gpu{gpu}.json", plan)

        results = {}
        local_full_http = None
        if gpu == 2 and (REF_6EF74BC / "r0p8/ours1/http/ROOTS.json").is_file():
            local_full_http = REF_6EF74BC / "r0p8/ours1/http"

        for spec in queue:
            need(program_hashes(REPO / "programs") == expected_programs,
                 "programs changed mid-sweep")
            row, arm_dir = run_or_reuse_arm(gpu, uuid, spec, out_dir, expected_programs, fit_sha)
            http_dir = arm_dir / spec.kind / "http"
            entry = dict(
                path=str(arm_dir),
                spec=spec.__dict__,
                kv_capacity_tokens=row["kv_capacity_tokens"],
                totals=row["metrics"]["all"],
                by_group=row["metrics"].get("by_group"),
            )
            if spec.kind == "native":
                ref_ours = REF_6EF74BC / spec.rate_tag / "ours1/http"
                if (ref_ours / "ROOTS.json").is_file():
                    pair = paired_report(http_dir, ref_ours)
                    atomic_write(arm_dir / "VS_OURSNEW_6EF74BC.json", pair)
                    entry["vs_oursnew_6ef74bc"] = dict(
                        native_cps=pair["baseline"]["credit_per_second"],
                        oursnew_cps=pair["variant"]["credit_per_second"],
                        speedup=(
                            pair["variant"]["credit_per_second"] / pair["baseline"]["credit_per_second"]
                            if pair["baseline"]["credit_per_second"] else None
                        ),
                    )
            else:
                if spec.name in ("full_gpu0", "full_gpu1"):
                    local_full_http = http_dir
                    ref_gpu2 = REF_6EF74BC / "r0p8/ours1/http"
                    if (ref_gpu2 / "ROOTS.json").is_file():
                        pair = paired_report(ref_gpu2, http_dir)
                        atomic_write(arm_dir / "VS_GPU2_6EF74BC.json", pair)
                        entry["vs_gpu2_6ef74bc"] = dict(
                            delta_cps=pair["variant"]["credit_per_second"] - pair["baseline"]["credit_per_second"],
                            delta_timely=pair["variant"]["timely"] - pair["baseline"]["timely"],
                        )
                elif local_full_http is not None:
                    pair = paired_report(local_full_http, http_dir)
                    atomic_write(arm_dir / "VS_FULL.json", pair)
                    entry["vs_full"] = dict(
                        delta_cps=pair["variant"]["credit_per_second"] - pair["baseline"]["credit_per_second"],
                        pct_cps=(
                            (pair["variant"]["credit_per_second"] - pair["baseline"]["credit_per_second"])
                            / pair["baseline"]["credit_per_second"] * 100.0
                        ),
                        delta_timely=pair["variant"]["timely"] - pair["baseline"]["timely"],
                        delta_timely_pp=(pair["variant"]["timely_rate"] - pair["baseline"]["timely_rate"]) * 100.0,
                    )
            results[spec.name] = entry
            atomic_write(out_dir / f"PROGRESS_gpu{gpu}.json", results)
            say("DONE_ARM", f"gpu{gpu}", spec.name, entry["totals"],
                entry.get("vs_full") or entry.get("vs_oursnew_6ef74bc") or entry.get("vs_gpu2_6ef74bc"))

        atomic_write(out_dir / f"SWEEP_gpu{gpu}.json",
                     dict(gate="PASS", gpu=gpu, gpu_uuid=uuid, plan=plan, results=results))
        say("SWEEP_PASS", f"gpu{gpu}")


def _abort(signum, _frame):
    raise RuntimeError(f"interrupted by signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _abort)
    signal.signal(signal.SIGTERM, _abort)
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        say("QUEUE_EXIT=1", repr(exc))
        raise
    say("QUEUE_EXIT=0")
