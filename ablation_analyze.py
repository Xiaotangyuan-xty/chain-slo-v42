import json
import re
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
records = {}
for audit in sorted((root / "formal").glob("*/audit_pass.json")):
    info = json.loads(audit.read_text())
    out = audit.parent
    single = json.loads((out / "SINGLE.json").read_text())
    roots = [r for r in json.loads((out / "http/ROOTS.json").read_text()) if r["phase"] == "main"]
    text = (out / "server.log").read_text(errors="replace")
    metric_logs = re.findall(
        r"Ours ablation metrics step=(\d+) total_s=([\d.]+) native_s=([\d.]+) native_calls=(\d+) "
        r"waiting_avg=([\d.]+) waiting_max=(\d+) visible_avg=([\d.]+) visible_max=(\d+) "
        r"expired_running=(\d+) expired_waiting=(\d+) kv_deferred=(\d+) cap_steps=(\d+) cap_free_min=(\S+)", text)
    native_logs = re.findall(r"average schedule time: ([\d.eE+-]+)", text)
    total_logs = re.findall(r"total schedule time: ([\d.eE+-]+)", text)
    types = {}
    for request_type, name in ((0, "latency"), (1, "throughput"), (2, "workflow")):
        subset = [r for r in roots if r["request_type"] == request_type]
        stages = [x for r in subset for stage in r["stages"] for x in stage]
        prompt = sum(x.get("prompt_tokens") or 0 for x in stages)
        output = sum(x.get("output_tokens") or 0 for x in stages)
        types[name] = dict(
            roots=len(subset), complete=sum(r["status"] == "COMPLETE" for r in subset),
            timely=single["metrics"][f"type:{name}"]["timely"],
            prompt_s=prompt / 1800, output_s=output / 1800,
            raw_s=(prompt + output) / 1800, weighted_s=(prompt + 8 * output) / 1800,
        )
    depths = {}
    for depth in range(2, 7):
        subset = [r for r in roots if r["request_type"] == 2 and len(r["topology"]) == depth]
        stages = [x for r in subset for stage in r["stages"] for x in stage]
        depths[str(depth)] = dict(
            roots=len(subset), complete=sum(r["status"] == "COMPLETE" for r in subset),
            work_receipts=sum((x.get("prompt_tokens") or 0) > 0 or (x.get("output_tokens") or 0) > 0 for x in stages),
        )
    runtime = single["runtime"]
    scheduler = dict()
    if metric_logs:
        last = metric_logs[-1]
        scheduler = dict(
            total_schedule_s=float(last[1]), native_schedule_s=float(last[2]),
            outer_schedule_s=float(last[1]) - float(last[2]), native_calls=int(last[3]),
            native_avg_ms=1000 * float(last[2]) / int(last[3]),
            waiting_avg=float(last[4]), waiting_max=int(last[5]),
            visible_avg=float(last[6]), visible_max=int(last[7]),
            kv_deferred=int(last[10]), cap_steps=int(last[11]), cap_free_min=last[12],
        )
    elif native_logs:
        scheduler = dict(native_avg_ms=1000 * float(native_logs[-1]),
                         native_schedule_s=float(total_logs[-1]) if total_logs else None)
    overall = single["metrics"]["all"]
    prompt = overall["weighted_tokens"] - 8 * overall["emitted_tokens"]
    records[(info["variant"], info["rate"])] = dict(
        variant=info["variant"], arm=info["arm"], rate=info["rate"], path=str(out),
        credit_s=overall["credit_per_second"], leakage=overall["leakage"],
        raw_s=(prompt + overall["emitted_tokens"]) / 1800,
        weighted_s=overall["weighted_tokens"] / 1800,
        output_s=overall["emitted_tokens"] / 1800,
        attainment=overall["timely_rate"], outcomes=overall["outcomes"],
        types=types, depths=depths, scheduler=scheduler,
        planner=runtime.get("planner_ablation"), expiry=runtime.get("expiry_mode"),
        visibility=runtime.get("native_visibility"), v3=runtime.get("v3"),
        kv_ablation=runtime.get("ablation"),
    )

serializable = {f"{variant}_r{rate}": value for (variant, rate), value in sorted(records.items())}
(root / "analysis.json").write_text(json.dumps(serializable, indent=2))
for rate in sorted({rate for _, rate in records}):
    print(f"\n## rate={rate}")
    print("| variant | weighted P+8D | raw P+D | Decode | Credit/s | Leakage | Attainment |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for (variant, r), record in sorted(records.items()):
        if r != rate:
            continue
        print(f"| {variant} | {record['weighted_s']:.2f} | {record['raw_s']:.2f} | "
              f"{record['output_s']:.2f} | {record['credit_s']:.2f} | "
              f"{100*record['leakage']:.2f}% | {100*record['attainment']:.2f}% |")
    if ("full", rate) in records:
        full = records[("full", rate)]
        print("\nDelta vs full, positive means the ablation is higher")
        for (variant, r), record in sorted(records.items()):
            if r == rate and variant != "full":
                print(variant, {key: round(record[key] - full[key], 4)
                                for key in ("weighted_s", "raw_s", "output_s", "credit_s")})
print("\nWrote", root / "analysis.json")
