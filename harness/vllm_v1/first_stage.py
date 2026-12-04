"""Compare time to the last first-stage sibling's first token on frozen traces."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from replay_http import compare, need, read_json


WIDE_ROOTS = ((3, 1), (3, 2, 1, 1))


def observations(roots, start, topology):
    cutoff, origin = start["cutoff"], start["origin"]
    result = {}
    for root in roots:
        shape = tuple(root["topology"])
        if root["phase"] != "main" or (shape != topology if topology is not None else shape[0] != 1):
            continue
        planned, deadline = root["planned"], root["deadline"]
        limit = min(deadline, cutoff) - planned
        stage = root["stages"][0] if root["stages"] else []
        stamps = [req["first_token"] for req in stage]
        stamp = max(stamps) if len(stamps) == shape[0] and all(
            t is not None and t < cutoff for t in stamps
        ) else None
        wait = stamp - planned if stamp is not None else None
        timely = root["status"] == "COMPLETE" and root["end"] < cutoff and root["end"] <= deadline
        result[root["collection_id"]] = (
            planned - origin, deadline - planned, wait, timely, limit,
        )
    return result


def report_group(reference, candidate):
    need(reference.keys() == candidate.keys() and bool(reference), "different or empty topology group")
    for cid in reference:
        need(all(math.isclose(reference[cid][i], candidate[cid][i], rel_tol=0, abs_tol=1e-6)
                 for i in (0, 1, 4)), "different arrival offsets, deadlines or cutoffs")

    def report(arm):
        waits = [row[2] for row in arm.values() if row[2] is not None]
        return dict(
            arrivals=len(arm),
            timely=sum(row[3] for row in arm.values()),
            all_first_tokens_observed=len(waits),
            all_first_tokens_before_slo_or_cutoff=sum(
                wait is not None and wait <= limit for _, _, wait, _, limit in arm.values()
            ),
            observed_median_wait_s=median(waits) if waits else None,
            restricted_mean_wait_s=mean(
                min(wait, limit) if wait is not None else limit for _, _, wait, _, limit in arm.values()
            ),
        )

    deltas = [candidate[cid][2] - reference[cid][2] for cid in reference
              if candidate[cid][2] is not None and reference[cid][2] is not None]
    before, after = report(reference), report(candidate)
    return dict(reference=before, candidate=after,
                restricted_mean_wait_delta_s=after["restricted_mean_wait_s"] - before["restricted_mean_wait_s"],
                paired_observed=len(deltas),
                paired_observed_median_delta_s=median(deltas) if deltas else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path, help="path to the reference arm's http/ receipts")
    ap.add_argument("candidate", type=Path, help="path to the candidate arm's http/ receipts")
    args = ap.parse_args()
    pair = compare(args.reference, args.candidate)
    artifacts = []
    for arm in (args.reference, args.candidate):
        roots, _ = read_json(arm / "ROOTS.json")
        start, _ = read_json(arm / "START.json")
        artifacts.append((roots, start))
    result = dict(window_seconds=pair["manifest"]["window_seconds"],
                  same_prompt_receipts=pair["same_prompt_receipts"],
                  same_attempted_inputs=pair["same_attempted_inputs"])
    for shape in WIDE_ROOTS:
        result[",".join(map(str, shape))] = report_group(*(observations(*raw, shape) for raw in artifacts))
    narrow = [observations(*raw, None) for raw in artifacts]
    if any(narrow):
        result["width_1_roots"] = report_group(*narrow)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
