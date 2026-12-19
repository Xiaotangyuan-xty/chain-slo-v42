"""Summarize audited six-method runs and paired deltas."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def record(report, row):
    single = read(Path(row["path"]) / "SINGLE.json")
    if single["manifest"]["window_seconds"] != 1800:
        raise ValueError("six-method summary accepts formal 1800-second runs only")
    values = single["metrics"]["all"]
    window = single["manifest"]["window_seconds"]
    weighted = values["weighted_tokens"]
    decode = values["emitted_tokens"]
    prompt = weighted - 8 * decode
    return dict(
        model=report["model"], rate=report["rate"], arm=row["arm"],
        source_hash=report["source_hash"], slurm_job_id=report["slurm_job_id"],
        raw_per_second=(prompt + decode) / window,
        weighted_per_second=weighted / window,
        goodput_per_second=values["credit_per_second"],
        request_goodput_per_second=values["timely"] / window,
        leakage=values["leakage"], timely_rate=values["timely_rate"],
        timely_roots=values["timely"], arrived=values["arrived"],
        prefill_per_second=prompt / window, decode_per_second=decode / window,
        path=row["path"], outcomes=values["outcomes"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    arms, deltas = [], []
    for path in sorted(args.results.glob("*/SIX_RESULT.json")):
        report = read(path)
        if not (path.parent / "audit_pass.json").is_file():
            raise ValueError(f"unaudited six-method run: {path.parent}")
        rows = report["rows"]
        if tuple(row["arm"] for row in rows) != tuple(report["arms"]):
            raise ValueError(f"arm order changed: {path.parent}")
        current = [record(report, row) for row in rows]
        arms.extend(current)
        by_arm = {row["arm"]: row for row in current}
        jitserve = by_arm["jitserve"]
        for baseline in ("vllm", "sarathi"):
            base = by_arm[baseline]
            deltas.append(dict(
                model=report["model"], rate=report["rate"],
                source_hash=report["source_hash"], from_arm=baseline,
                to_arm="ours", from_goodput=base["goodput_per_second"],
                to_goodput=by_arm["ours"]["goodput_per_second"],
                delta_goodput=(by_arm["ours"]["goodput_per_second"] / base["goodput_per_second"] - 1),
                delta_raw=(by_arm["ours"]["raw_per_second"] / base["raw_per_second"] - 1),
                delta_weighted=(by_arm["ours"]["weighted_per_second"] / base["weighted_per_second"] - 1),
                delta_vs_jitserve=(by_arm["ours"]["goodput_per_second"] / jitserve["goodput_per_second"] - 1),
                path=str(path.parent),
            ))
    result = dict(generated_at=datetime.now(timezone.utc).isoformat(), arms=arms, deltas=deltas)
    (args.results / "six_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, rows in (("six_arms.csv", arms), ("six_deltas.csv", deltas)):
        if not rows:
            continue
        fields = [key for key in rows[0] if key != "outcomes"]
        with (args.results / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row.get(key) for key in fields} for row in rows)


if __name__ == "__main__":
    main()
