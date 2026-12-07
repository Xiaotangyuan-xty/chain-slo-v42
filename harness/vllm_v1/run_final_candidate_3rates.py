"""Verify no_ft_no_preempt (6ef74bc without fast_track and proactive preemption) across 0.8/0.6/0.4 on GPU2."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
import signal
import statistics
import sys
import traceback

from importlib.metadata import version

REPO = Path(__file__).resolve().parent
if (REPO / "harness/vllm_v1").is_dir():
    HERE = REPO / "harness/vllm_v1"
else:
    HERE = REPO
    REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from launch_pair import FIT, program_hashes
from replay_http import need, sha
from run_ablation_sweep import paired_report
from run_paper_0p8_matrix import (
    ArmSpec, GPU_UUIDS, REF_6EF74BC, atomic_write, run_or_reuse_arm, say,
)

ANEW_REF = Path("/mnt/sda1/taig/oursnew-official-anew-gpu2.vZyhzb/results")

ARMS = (
    ArmSpec("cand_r0p8", "ours1", "r0p8_g3_A", "r0p8", "no_ft_no_preempt", "zombie_fast"),
    ArmSpec("cand_r0p6", "ours1", "r0p6_g2_A", "r0p6", "no_ft_no_preempt", "zombie_fast"),
    ArmSpec("cand_r0p4", "ours1", "r0p4_g1_A", "r0p4", "no_ft_no_preempt", "zombie_fast"),
)


def summarize_tuning(arm_dir: Path) -> dict:
    path = arm_dir / "ours1/tuning.jsonl"
    if not path.is_file():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sched = [r for r in rows if r.get("event") == "schedule"]
    busy = [r for r in sched if r.get("ready_decode", 0) > 10]
    cpu = sorted(r["cpu_ms"] for r in sched if "cpu_ms" in r)
    rd = [r["ready_decode"] for r in busy]
    tau = [r["token_seconds"] for r in busy]
    return dict(
        samples=len(sched),
        cpu_p50_ms=cpu[len(cpu) // 2] if cpu else None,
        cpu_p95_ms=cpu[min(len(cpu) - 1, int(0.95 * len(cpu)))] if cpu else None,
        ready_decode_p50=statistics.median(rd) if rd else None,
        tau_p50_s=statistics.median(tau) if tau else None,
    )


def main():
    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu = 2
    uuid = GPU_UUIDS[gpu]
    with (out_dir / "queue_cand_gpu2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(version("vllm") == "0.34.0", "wrong vLLM version")
        expected_programs = program_hashes(REPO / "programs")
        fit_sha = sha(FIT.read_bytes())

        plan = dict(
            mode="no_ft_no_preempt_3rates", gpu=gpu, gpu_uuid=uuid, vllm=version("vllm"),
            fit_sha256=fit_sha, program_sha256=expected_programs,
            arms=[s.__dict__ for s in ARMS],
        )
        atomic_write(out_dir / "PLAN.json", plan)
        results = {}

        for spec in ARMS:
            need(program_hashes(REPO / "programs") == expected_programs, "programs drifted")
            row, arm_dir = run_or_reuse_arm(gpu, uuid, spec, out_dir, expected_programs, fit_sha)
            http_dir = arm_dir / "ours1/http"
            ref_6ef = REF_6EF74BC / spec.rate_tag / "ours1/http"
            ref_anew = ANEW_REF / spec.rate_tag / "anew/http"
            vs_6ef = paired_report(ref_6ef, http_dir)
            vs_anew = paired_report(ref_anew, http_dir)
            atomic_write(arm_dir / "VS_6EF74BC.json", vs_6ef)
            atomic_write(arm_dir / "VS_ANEW.json", vs_anew)

            def summary(pair):
                b, v = pair["baseline"], pair["variant"]
                return dict(
                    baseline_cps=b["credit_per_second"],
                    variant_cps=v["credit_per_second"],
                    delta_cps=v["credit_per_second"] - b["credit_per_second"],
                    pct_cps=(v["credit_per_second"] - b["credit_per_second"]) / b["credit_per_second"] * 100.0,
                    delta_timely=v["timely"] - b["timely"],
                    delta_timely_pp=(v["timely_rate"] - b["timely_rate"]) * 100.0,
                )

            tele = summarize_tuning(arm_dir)
            results[spec.name] = dict(
                path=str(arm_dir),
                rate_tag=spec.rate_tag,
                kv_capacity_tokens=row["kv_capacity_tokens"],
                totals=row["metrics"]["all"],
                telemetry=tele,
                vs_6ef74bc=summary(vs_6ef),
                vs_anew=summary(vs_anew),
            )
            atomic_write(out_dir / "PROGRESS.json", results)
            say("DONE_ARM", spec.name, results[spec.name]["totals"],
                "vs_6ef74bc", results[spec.name]["vs_6ef74bc"],
                "vs_anew", results[spec.name]["vs_anew"],
                "telemetry", tele)

        atomic_write(out_dir / "SWEEP.json",
                     dict(gate="PASS", gpu=gpu, gpu_uuid=uuid, plan=plan, results=results))
        say("CAND_SWEEP_PASS")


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
