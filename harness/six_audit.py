"""Cross-check each submitted member, including successors unique to one arm."""
import math
from itertools import combinations

from .replay_http import audited_trace, need, read_json


def frozen_jobs(main, warmup):
    return {(phase, job["collection_id"]): (job, stages)
            for phase, plans in (("main", main), ("warmup", warmup))
            for job, stages in plans}


def native_receipts(roots, start, jobs):
    observed = {}
    for root in roots:
        key = (root["phase"], root["collection_id"])
        job, stages = jobs[key]
        need(root["task_id"] == job["task_id"] and root["domain"] == job["domain"]
             and root["topology"] == job["stage_widths"]
             and root["received_slo"] == job["received_slo"]
             and root["request_type"] == job.get("request_type", 2),
             f"root contract changed: {key}")
        if key[0] == "main":
            need(math.isclose(root["planned"] - start["origin"], job["arrival_offset_seconds"],
                              abs_tol=1e-6, rel_tol=0), f"arrival changed: {key}")
        ttft, tbt, ttl = job["received_slo"]
        if root["request_type"] == 2:
            ttl *= len(stages)
        elif root["request_type"] == 0:
            ttl = max(ttl, ttft + stages[0][0]["generation_cap"] * tbt)
        need(abs(root["deadline"] - root["planned"] - ttl) < 1e-6, f"deadline changed: {key}")
        for sid, stage in enumerate(root["stages"]):
            for index, req in enumerate(stage):
                rid = (*key, sid, index)
                entry = stages[sid][index]
                need(req["prompt_sha256"] == entry["prompt_sha256"]
                     and req["cap"] == entry["generation_cap"]
                     and req["target"] == entry["output_tokens"], f"frozen input changed: {rid}")
                reason = req["finish_reason"]
                need(req.get("policy_outcome") != "engine_abort", f"engine abort: {rid}")
                if req["end"] is not None or reason == "stop":
                    need(reason == "stop" and req["output_tokens"] == req["target"],
                         f"wrong native termination: {rid}")
                else:
                    need(reason in (None, "abort"), f"unexpected terminal reason: {rid}")
                if reason is None and req["first_token"] is None and not req["output_tokens"]:
                    continue  # censored before first frame, or rejected before generation
                digest = req.get("prompt_token_sha256")
                count = req.get("input_token_count")
                need(req["start"] is not None and req.get("native_target") == req["target"]
                     and req.get("native_cap") == req["cap"]
                     and type(count) is int and count > 0 and digest
                     and (req["prompt_tokens"] == count or
                          (reason == "abort" and not req["output_tokens"]
                           and 0 <= req["prompt_tokens"] <= count)),
                     f"invalid first-frame receipt: {rid}")
                observed[rid] = (count, digest)
    return observed


def audit_arm(directory, single, manifest, jobs):
    http = directory / "http"
    result, inputs, completed = audited_trace(http)
    need(result["manifest"] == manifest, "wrong frozen replay manifest")
    need(all(single.get(k) == value for k, value in result.items()),
         "SINGLE does not reproduce audited HTTP result")
    engine, _ = read_json(directory / "ENGINE_CONFIG.json")
    need(engine == single["runtime"], "engine receipt differs from SINGLE")
    roots, _ = read_json(http / "ROOTS.json")
    start, _ = read_json(http / "START.json")
    observed = native_receipts(roots, start, jobs)
    need(bool(completed), "no completed member receipts")
    return inputs, observed, completed


def cross_audit(arms):
    pairs = []
    for left, right in combinations(arms, 2):
        counts = dict(left=left, right=right)
        for label, a, b in zip(("inputs", "observed", "completed"), arms[left], arms[right]):
            common = a.keys() & b.keys()
            need(bool(common), f"{left}/{right}: no shared {label}")
            for rid in common:
                need(a[rid] == b[rid], f"{left}/{right}: {label} mismatch at {rid}")
            counts[label] = len(common)
        pairs.append(counts)
    return pairs
