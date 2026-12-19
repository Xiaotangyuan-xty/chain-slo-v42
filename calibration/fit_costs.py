"""Fit bounded critical-path costs on synthetic traces; never feed targets to the server."""
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("prefill_tokens_per_decode_unit", "interstage_gap_decode_units",
        "forecast_guard_decode_units", "service_safety_factor")
BASE = (256, 24, 25, 1.08)
QUANTILE = .75


def samples(directory, with_details=False):
    from collections import Counter

    data = json.loads((directory / "SINGLE.json").read_text())
    runtime = data["runtime"]
    assert data["gate"] == "PASS" and not data["swap_aborts"]
    assert runtime["backend"] == "jitserve" and not runtime["policy_flags"]
    assert runtime["v3"]["mode"] == "a" and runtime["kv_knee_cap_ratio"] == 1
    config = json.loads((directory / "SERVER_CONFIG.json").read_text())
    argv = config["argv"]
    model = Path(argv[argv.index("--model") + 1]).name
    identity = dict(model=model, tp=runtime["tensor_parallel_size"],
                    context=runtime["max_model_len"], fit_sha256=runtime["fit_sha256"],
                    slots=runtime["slots"], batch=runtime["max_num_batched_tokens"])
    dispatch = {}
    for line in (directory / "server.log").read_text(errors="replace").splitlines():
        if "FIT_DISPATCH " in line:
            chain, stage, member, stamp, seconds = line.split("FIT_DISPATCH ")[1].split()
            dispatch.setdefault((chain, int(stage), int(member)), (float(stamp), float(seconds)))
    start = json.loads((directory / "http/START.json").read_text())
    rows, first = [], []
    selection = Counter()
    for root in json.loads((directory / "http/ROOTS.json").read_text()):
        selection["roots"] += 1
        if root["phase"] != "main":
            selection["non_main"] += 1
            continue
        if root["status"] != "COMPLETE":
            selection["incomplete"] += 1
            continue
        stages = root["stages"]
        stamp, tick = min(dispatch[root["chain_id"], 0, m["member"]] for m in stages[0])
        if stamp < start["origin"] + 10:
            selection["early_dispatch"] += 1
            continue
        if stamp > start["cutoff"] - 60:
            selection["late_dispatch"] += 1
            continue
        selection["eligible"] += 1
        segment = min(2, int(3 * (stamp - start["origin"]) / (start["cutoff"] - start["origin"])))
        selection[f"load_segment_{segment}"] += 1
        selection[f"topology_{len(stages)}"] += 1
        for sid, stage in enumerate(stages):
            for m in stage:
                member_stamp, member_tick = dispatch[root["chain_id"], sid, m["member"]]
                assert m["start"] <= member_stamp <= m["first_token"] <= m["end"]
                if member_stamp > start["origin"] + 10:
                    first.append((m["prompt_tokens"], (m["first_token"] - member_stamp) / member_tick))
        p = sum(max(m["prompt_tokens"] for m in stage) for stage in stages)
        d = sum(max(m["output_tokens"] for m in stage) for stage in stages)
        rows.append((p, d, len(stages) - 1, (root["end"] - stamp) / tick, tick))
    if len(rows) < 100 or sum(r[2] > 0 for r in rows) < 10:
        raise ValueError("insufficient completed probes")
    result = (identity, start["seed"], np.array(rows).T, np.array(first).T)
    if with_details:
        selection["ttft_members"] = len(first)
        return (*result, dict(selection))
    return result


def fit(rows, first):
    p, d, gaps, actual, _ = rows
    tokens, ttft = first
    unit = min((64, 96, 128, 160, 192, 256, 320, 384, 448, 512),
               key=lambda u: np.mean(abs(1 + tokens / u - ttft)))
    candidates = []
    for gap in range(0, 49, 2):
        for factor in (1., 1.04, 1.08, 1.12, 1.16, 1.20, 1.25, 1.30):
            residual = actual - factor * (d + p / unit + gap * gaps)
            guard = float(np.clip(np.quantile(residual, QUANTILE), 0, 64))
            error = residual - guard
            loss = np.mean(np.maximum(QUANTILE * error, (QUANTILE - 1) * error))
            candidates.append((loss, (unit, gap, guard, factor)))
    return min(candidates)[1]


def metrics(rows, first, params):
    p, d, gaps, actual, tick = rows
    unit, gap, guard, factor = params
    error = factor * (d + p / unit + gap * gaps) + guard - actual
    return dict(n=len(d), workflows=int(sum(gaps>0)),
                mae_s=float(np.mean(abs(error)*tick)),
                workflow_mae_s=float(np.mean((abs(error)*tick)[gaps>0])),
                mean_error_s=float(np.mean(error*tick)),
                tick_median_s=float(np.median(tick)),
                tick_default_fraction=float(np.mean(np.isclose(tick, .05))),
                coverage=float(np.mean(error >= 0)),
                loss=float(np.mean(np.maximum(-QUANTILE*error, (1-QUANTILE)*error))),
                ttft_mae_ticks=float(np.mean(abs(1 + first[0]/unit - first[1]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train", type=Path)
    ap.add_argument("holdout", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    identity, seed, rows, first, selection = samples(args.train, with_details=True)
    params = fit(rows, first)
    other, held_seed, valid, valid_first, held_selection = samples(args.holdout, with_details=True)
    if other != identity or (seed, held_seed) != (38101, 38102):
        raise ValueError("probe identity or split mismatch")
    result = dict(identity=identity, parameters=dict(zip(KEYS,params)),
                  train=metrics(rows, first, params), baseline=metrics(valid, valid_first, BASE),
                  validation=metrics(valid, valid_first, params),
                  selection=dict(train=selection, validation=held_selection),
                  train_run=args.train.name, validation_run=args.holdout.name)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
