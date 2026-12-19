import csv
import fcntl
import json
import os
import re
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / "summary.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    rows = []
    for audit in sorted((root / "formal").glob("*/audit_pass.json")):
        info = json.loads(audit.read_text())
        out = audit.parent
        single = json.loads((out / "SINGLE.json").read_text())
        metrics = single["metrics"]
        overall = metrics["all"]
        prompt = overall["weighted_tokens"] - 8 * overall["emitted_tokens"]
        window = single["manifest"]["window_seconds"]
        text = (out / "server.log").read_text(errors="replace")
        ablation_logs = re.findall(r"Ours ablation metrics step=(\d+) total_s=([\d.]+) native_s=([\d.]+) native_calls=(\d+) waiting_avg=([\d.]+) waiting_max=(\d+) visible_avg=([\d.]+) visible_max=(\d+) expired_running=(\d+) expired_waiting=(\d+) kv_deferred=(\d+) cap_steps=(\d+) cap_free_min=(\S+)", text)
        native_logs = re.findall(r"average schedule time: ([\d.eE+-]+)", text)
        row = dict(
            variant=info["variant"], arm=info["arm"], rate=info["rate"],
            credit_s=overall["credit_per_second"], leakage=overall["leakage"],
            prompt_s=prompt / window, output_s=overall["emitted_tokens"] / window,
            raw_s=(prompt + overall["emitted_tokens"]) / window,
            weighted_s=overall["weighted_tokens"] / window,
            attainment=overall["timely_rate"],
            latency=metrics["type:latency"]["timely_rate"],
            throughput=metrics["type:throughput"]["timely_rate"],
            workflow=metrics["type:workflow"]["timely_rate"],
            roots=overall["arrived"], path=str(out),
            native_total_s="", native_avg_ms="", waiting_avg="", waiting_max="",
            visible_avg="", visible_max="", kv_deferred="", cap_steps="", cap_free_min="",
        )
        if ablation_logs:
            last = ablation_logs[-1]
            row.update(
                native_total_s=float(last[2]), native_avg_ms=1000 * float(last[2]) / int(last[3]),
                waiting_avg=float(last[4]), waiting_max=int(last[5]),
                visible_avg=float(last[6]), visible_max=int(last[7]),
                kv_deferred=int(last[10]), cap_steps=int(last[11]), cap_free_min=last[12],
            )
        elif native_logs:
            row["native_avg_ms"] = 1000 * float(native_logs[-1])
        rows.append(row)
    if rows:
        with (root / "summary.tmp").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(root / "summary.tmp", root / "summary.csv")
    progress = dict(passed=len(rows), expected=int(os.environ.get("EXPECTED_FORMAL", "12")),
                    variants=sorted(row["variant"] for row in rows))
    (root / "progress.tmp").write_text(json.dumps(progress, indent=2))
    os.replace(root / "progress.tmp", root / "progress.json")
    print("FORMAL_PASS", len(rows), progress["variants"])
