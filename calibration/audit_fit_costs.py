"""Audit the full donor predictor separately from the known-length service fit."""
import json
import statistics
from pathlib import Path

from ours1.chain_forecast import StageForecaster
from ours1.v1_policy import RequestView
from replay_http import audited_trace, compare


def donor_error(directory, bank, costs):
    data = json.loads((directory / "SINGLE.json").read_text())
    model = StageForecaster.load(
        bank, costs=costs, domain_agnostic=True, adaptive_throughput=True,
        kv_bw_crossover=data["runtime"]["kv_bw_crossover"])
    assert model.fit_sha256 == data["runtime"]["fit_sha256"]
    start = json.loads((directory / "http/START.json").read_text())
    dispatch = {}
    for line in (directory / "server.log").read_text(errors="replace").splitlines():
        if "FIT_DISPATCH " in line:
            chain, stage, member, at, tick = line.split("FIT_DISPATCH ")[1].split()
            if stage == member == "0":
                dispatch.setdefault(chain, (float(at), float(tick)))
    errors = []
    for r in json.loads((directory / "http/ROOTS.json").read_text()):
        if r["status"] != "COMPLETE" or r["phase"] != "main":
            continue
        at, tick = dispatch[r["chain_id"]]
        if not start["origin"] + 10 <= at <= start["cutoff"] - 60:
            continue
        assert r["topology"][0] == 1
        first = r["stages"][0][0]
        caps = tuple(stage[0]["cap"] for stage in r["stages"])
        meta = dict(request_type=r["request_type"], chain_domain=r["domain"],
                    stages=len(caps), widths=tuple(r["topology"]), observed={},
                    neighbor_cache={}, generation_caps=caps)
        view = RequestView(r["chain_id"], first["prompt_tokens"], 0, 0, caps[0], at)
        estimate = model.estimate(meta, 0, [view.forecast_view(0, caps[0])], r["deadline"]-at, tick)
        errors.append(abs(estimate["critical_median_seconds"] - (r["end"]-at)))
    return statistics.mean(errors)


def audit(profile, bank):
    meta = json.loads(profile.read_text())
    for key in ("train_run", "validation_run"):
        directory = Path("..") / meta[key]
        audited_trace(directory / "http")
    validation = Path("..") / meta["validation_run"]
    model = profile.stem
    base, candidate = [next(Path(".").glob(f"{model}_{arm}_*/SINGLE.json"))
                       for arm in ("base", "calibrated")]
    old, new = [json.loads(f.read_text()) for f in (base, candidate)]
    assert old["runtime"]["gpu_uuids"] == new["runtime"]["gpu_uuids"]
    assert old["runtime"]["costs"] is None and new["runtime"]["costs"] == meta["parameters"]
    pair = compare(base.parent / "http", candidate.parent / "http")
    assert pair["gate"] == "PASS"
    row = dict(model=model, tp=meta["identity"]["tp"], **meta["parameters"],
               fit_n=meta["train"]["n"], valid_n=meta["validation"]["n"],
               shared_receipts=pair["same_prompt_receipts"])
    for label, run, stat, costs in (("base", old, "baseline", None),
                                    ("cal", new, "validation", meta["parameters"])):
        a = run["metrics"]["all"]
        window = run["manifest"]["window_seconds"]
        row[label+"_mae"] = meta[stat]["mae_s"]
        row[label+"_donor_mae"] = donor_error(validation, bank, costs)
        row[label+"_coverage"] = meta[stat]["coverage"]
        row[label+"_weighted"] = a["weighted_tokens"]/window
        row[label+"_raw"] = (a["weighted_tokens"] - 7*a["emitted_tokens"])/window
        row[label+"_goodput"] = a["credit_per_second"]
        row[label+"_leakage"] = a["leakage"]
        for request in ("latency", "throughput", "workflow"):
            row[label+"_"+request] = run["metrics"]["type:"+request]["timely_rate"]
    return row

if __name__ == "__main__":
    import argparse
    import csv
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("profiles", nargs="+", type=Path)
    args = parser.parse_args()
    writer = None
    for profile in args.profiles:
        row = audit(profile, args.bank)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
