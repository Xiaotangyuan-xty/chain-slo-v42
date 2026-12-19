"""Summarize immutable 1800-second pair results without mixing measurement windows."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def rate_tpot(roots):
    values = {}
    for root in roots:
        if root["phase"] != "main" or root["request_type"] != 0:
            continue
        member = root["stages"][0][0]
        if member["output_tokens"] < 2 or member["end"] is None:
            continue
        tier = str(root["slo_tier"])
        tpot = 1000 * (member["end"] - member["first_token"]) / (member["output_tokens"] - 1)
        values.setdefault(tier, []).append(tpot)
    return {tier: dict(completed=len(samples), median_ms=statistics.median(samples),
                       p90_ms=sorted(samples)[int(.9 * (len(samples) - 1))])
            for tier, samples in sorted(values.items())}


def arm_record(pair, row):
    single = read(Path(row["path"]) / "SINGLE.json")
    assert single["manifest"]["window_seconds"] == 1800
    overall = single["metrics"]["all"]
    window = single["manifest"]["window_seconds"]
    prompt = overall["weighted_tokens"] - 8 * overall["emitted_tokens"]
    roots = read(Path(row["path"]) / "http/ROOTS.json")
    record = dict(model=pair["model"], rate=pair["rate"], arm=row["arm"],
                  source_hash=pair["source_hash"], slurm_job_id=pair["slurm_job_id"],
                  status="complete" if "outcomes" in row else "running",
                  raw_per_second=(prompt + overall["emitted_tokens"]) / window,
                  weighted_per_second=overall["weighted_tokens"] / window,
                  goodput_per_second=overall["credit_per_second"],
                  request_goodput_per_second=overall["timely"] / window,
                  leakage=overall["leakage"], timely_rate=overall["timely_rate"],
                  timely_roots=overall["timely"],
                  prefill_per_second=prompt / window,
                  decode_per_second=overall["emitted_tokens"] / window,
                  path=row["path"])
    for kind in ("latency", "throughput", "workflow"):
        record[kind + "_timely_rate"] = single["metrics"]["type:" + kind]["timely_rate"]
    record["tier_metrics"] = {key.removeprefix("tier:"): value for key, value in single["metrics"].items()
                              if key.startswith("tier:")}
    record["latency_tpot"] = rate_tpot(roots)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    arms, pairs = [], []
    for path in sorted(args.results.glob("*/PAIR_RESULT.json")):
        if (path.parent / "NOT_COMPARABLE.json").is_file():
            continue
        pair = read(path)
        complete = (path.parent / "audit_pass.json").is_file()
        if len(pair["rows"]) != 2:
            if args.require_complete:
                raise ValueError(f"incomplete pair: {path.parent}")
            for row in pair["rows"]:
                arms.append(dict(arm_record(pair, row), status="partial"))
            continue
        if not complete and args.require_complete:
            raise ValueError(f"unaudited pair: {path.parent}")
        records = [arm_record(pair, row) for row in pair["rows"]]
        for record in records:
            record["status"] = "complete" if complete else "partial"
        arms.extend(records)
        first, second = records
        if first["source_hash"] != second["source_hash"] or first["model"] != second["model"]:
            raise ValueError(f"pair identity changed: {path.parent}")
        delta = {metric: (second[metric] / first[metric] - 1 if first[metric] else None)
                 for metric in ("raw_per_second", "weighted_per_second", "goodput_per_second")}
        pairs.append(dict(model=pair["model"], rate=pair["rate"], source_hash=pair["source_hash"],
                          slurm_job_id=pair["slurm_job_id"], status="complete" if complete else "partial",
                          from_arm=first["arm"], to_arm=second["arm"],
                          from_goodput=first["goodput_per_second"], to_goodput=second["goodput_per_second"],
                          from_raw=first["raw_per_second"], to_raw=second["raw_per_second"],
                          from_weighted=first["weighted_per_second"], to_weighted=second["weighted_per_second"],
                          from_leakage=first["leakage"], to_leakage=second["leakage"],
                          delta_goodput=delta["goodput_per_second"], delta_raw=delta["raw_per_second"],
                          delta_weighted=delta["weighted_per_second"], path=str(path.parent)))
    result = dict(generated_at=datetime.now(timezone.utc).isoformat(), arms=arms, pairs=pairs)
    (args.results / "formal_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    flat = [dict(pair, **{key: value for key, value in pair.items()})
            for pair in pairs]
    for name, rows in (("formal_pairs.csv", flat), ("formal_arms.csv", arms)):
        if not rows:
            continue
        fields = [key for key in rows[0] if key not in ("tier_metrics", "latency_tpot")]
        with (args.results / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows([{key: row.get(key) for key in fields} for row in rows])
    for arm in arms:
        if arm["status"] != "complete":
            print("PARTIAL_ARM", arm["model"], arm["rate"], arm["arm"], arm["goodput_per_second"])
    for pair in pairs:
        print(pair["status"], pair["model"], pair["rate"], pair["from_arm"], "->", pair["to_arm"],
              "Goodput", pair["delta_goodput"], "raw", pair["delta_raw"],
              "weighted", pair["delta_weighted"])


if __name__ == "__main__":
    main()
