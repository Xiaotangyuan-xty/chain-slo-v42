"""Replay an existing audited frozen workload against one vLLM V1 arm."""

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), sha(raw)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(study, workload_path, requested_window, smoke):
    freeze, freeze_sha = read_json(study / "REPLAY_FREEZE.json")
    need(freeze["gate"] == "PASS", "frozen reference did not pass its audit")
    work, work_sha = read_json(workload_path)
    need(work["N"] == len(work["main"]), "workload N does not match its list of roots")
    tasks = {}
    for path in sorted((study / "data/replay/data/prepared").glob("*.json")):
        if not path.stem.endswith(("_formal", "_warmup")):
            continue
        rows, digest = read_json(path)
        need(digest == freeze["files"][str(path.relative_to(study))], f"changed replay file: {path.name}")
        for row in rows:
            need(row["id"] not in tasks and row["frozen_replay"], "duplicate or live task in replay")
            tasks[row["id"]] = row

    def check_root(job):
        task = tasks[job["task_id"]]
        stages = task["replay_stages"]
        need([len(s) for s in stages] == job["stage_widths"] and
             bool(stages) and all(stages) and task["domain"] == job["domain"],
             "frozen workflow graph or domain mismatch")
        need(math.isfinite(job["received_slo"][2]) and job["received_slo"][2] > 0, "invalid SLO")
        for stage in stages:
            cap = stage[0]["generation_cap"]
            need(type(cap) is int and cap > 0, "invalid generation cap")
            for entry in stage:
                n = entry["output_tokens"]
                need(entry["generation_cap"] == cap and type(n) is int and 1 <= n <= cap,
                     "nonuniform stage cap or invalid replay target")
                need(sha(entry["prompt"].encode()) == entry["prompt_sha256"], "changed frozen prompt")
        return stages

    window = work["H"] if requested_window is None else requested_window
    need(math.isfinite(window) and 0 < window <= work["H"], "window must be within the workload")
    main, seen_ids = [], set()
    offset = -1
    for job in work["main"]:
        t = job["arrival_offset_seconds"]
        need(math.isfinite(t) and 0 <= t < work["H"] and t >= offset, "bad arrival sequence")
        offset = t
        cid = job["collection_id"]
        need(cid not in seen_ids, "duplicate workload root")
        seen_ids.add(cid)
        if t < window:
            main.append((job, check_root(job)))
    warmup = [(j, check_root(j)) for j in work.get("warmup", ())]
    if smoke:
        # Take one actual frozen root of each (request_type, shape) in the window,
        # submitted together to exercise mixed types and Cohort under a small budget.
        choices = {}
        for job, stages in main:
            choices.setdefault((int(job.get("request_type", 2)), tuple(job["stage_widths"])), (job, stages))
        main = [
            ({**j, "arrival_offset_seconds": 0.1 * i}, stages)
            for i, (j, stages) in enumerate(choices.values())
        ]
        warmup = []
    need(bool(main), "no roots in the selected window")
    manifest = dict(accounting_version=2, workload_sha256=work_sha, freeze_sha256=freeze_sha,
                    seed=work["seed"], source_rate=work["rate"], window_seconds=window,
                    smoke=smoke,
                    roots=[j["collection_id"] for j, _ in main],
                    warmup_roots=[j["collection_id"] for j, _ in warmup])
    return main, warmup, manifest


def build_payload(model, chain, stages, domain, stage, member, deadline,
                  *, ttft_slo=None, tbt_slo=None, ttft_deadline=None, request_type=None):
    entry = stages[stage][member]
    cap, target = entry["generation_cap"], entry["output_tokens"]
    metadata = dict(chain_id=chain, domain=domain, stage_widths=[len(s) for s in stages],
                    stage=stage, member=member, deadline_unix_s=deadline,
                    generation_caps=[s[0]["generation_cap"] for s in stages])
    if request_type is not None:
        metadata["request_type"] = request_type
    if ttft_slo is not None and tbt_slo is not None:
        metadata["ttft_slo_s"] = float(ttft_slo)
        metadata["tbt_slo_s"] = float(tbt_slo)
        if ttft_deadline is not None:
            metadata["ttft_deadline_unix_s"] = float(ttft_deadline)
    return dict(model=model, prompt=entry["prompt"], max_tokens=cap, temperature=0,
                seed=42 + int(member) + 100 * stage, ignore_eos=True, stream=True,
                return_token_ids=True, stream_options={"include_usage": True},
                vllm_xargs={"ours1": json.dumps(metadata, separators=(",", ":")),
                            "ours1_replay_target": target})


EARLY_STOPS = ("early_stop_low_value", "early_stop_competition")
RESCUE_STOPS = ("rescue_preempted", "rescue_expired")


class Stream:
    """Count model tokens, not detokenized text; retain partial counts at cutoff."""

    def __init__(self, row):
        self.row = row
        self.done = False
        self.tokens = []
        self.prompt = None
        self.usage = None

    def feed(self, raw, stamp):
        line = raw.strip()
        if not line or line.startswith(b":"):
            return
        need(line.startswith(b"data:"), "unexpected completion-stream framing")
        data = line[5:].strip()
        if data == b"[DONE]":
            self.done = True
            return
        event = json.loads(data)
        if "error" in event:
            raise ValueError("engine emitted an error: " + str(event["error"])[:256])
        if event.get("usage") is not None:
            self.usage = event["usage"]
        for choice in event.get("choices", ()):
            need(choice.get("index") == 0, "multiple choices in a one-request replay")
            ids = choice.get("prompt_token_ids")
            if ids is not None:
                need(self.prompt is None or ids == self.prompt, "prompt ID sequence changed midstream")
                self.prompt = ids
                self.row["prompt_tokens"] = len(ids)
            delta = choice.get("token_ids") or ()
            if delta:
                need(not self.row["finish_reason"], "token received after terminal choice")
                if not self.tokens:
                    self.row["first_token"] = stamp
                self.tokens.extend(delta)
            if choice.get("finish_reason"):
                self.row["finish_reason"] = choice["finish_reason"]
                if choice["finish_reason"] == "abort":
                    reason = choice.get("stop_reason")
                    computed = choice.get("computed_prompt_tokens")
                    need(reason in ("expired_waiting", "expired_running", *EARLY_STOPS)
                         and self.prompt is not None and type(computed) is int
                         and 0 <= computed <= len(self.prompt)
                         and (not self.tokens or computed == len(self.prompt))
                         and (reason not in EARLY_STOPS or 0 < len(self.tokens) < self.row["target"])
                         and (reason != "expired_waiting" or not self.tokens and computed == 0),
                         "invalid policy termination receipt")
                    self.row.update(policy_outcome=reason, prompt_tokens=computed)
        self.row["output_tokens"] = len(self.tokens)
        need(len(self.tokens) <= self.row["target"], "replay target overshot")

    def finalize(self):
        if self.row.get("policy_outcome"):
            need(self.done and self.usage is not None and
                 self.usage["completion_tokens"] == len(self.tokens) and
                 self.usage["prompt_tokens"] == len(self.prompt),
                 "incomplete policy termination receipt")
            return False
        need(self.done and self.row["finish_reason"] == "length", "missing exact-length terminal response")
        need(self.usage is not None and self.prompt is not None, "missing native prompt or usage receipt")
        need(self.usage["prompt_tokens"] == len(self.prompt) and
             self.usage["completion_tokens"] == len(self.tokens) == self.row["target"],
             "prompt or completion tokens differ from wire usage")
        self.row["prompt_tokens"] = len(self.prompt)
        self.row["prompt_token_sha256"] = sha(json.dumps(self.prompt, separators=(",", ":")).encode())


ANEW_POLICIES = ("jitserve", "ltr", "autellix", "ours")


class AnewStream:
    """Parse the upstream NUL stream with output-only benchmark receipts."""

    def __init__(self, row):
        self.row = row
        self.pending = bytearray()
        self.prompt = None

    def feed(self, chunk, stamp):
        self.pending.extend(chunk)
        while (end := self.pending.find(b"\0")) >= 0:
            event = json.loads(bytes(self.pending[:end]))["replay_receipt"]
            del self.pending[:end + 1]
            prompt = event["prompt_tokens"], event["prompt_sha256"]
            count = event["output_tokens"]
            need((self.prompt is None or prompt == self.prompt)
                 and self.row["output_tokens"] <= count <= self.row["target"],
                 "Anew stream changed its prompt or token counts")
            if "native_target" in event:
                need(self.prompt is None and type(event["native_target"]) is int
                     and event["native_target"] == self.row["target"]
                     and event.get("native_cap") == self.row["cap"], "native replay target mismatch")
                self.row["native_cap"] = event["native_cap"]
                self.row["native_target"] = event["native_target"]
                self.row["prompt_token_sha256"] = prompt[1]
                self.row["input_token_count"] = prompt[0]
            self.prompt = prompt
            if count and self.row["first_token"] is None:
                self.row["first_token"] = stamp
            if count:
                self.row["prompt_tokens"], self.row["prompt_token_sha256"] = prompt
            self.row["output_tokens"] = count
            self.row["finish_reason"] = event["reason"]
            if "policy_outcome" in event:
                reason = event["policy_outcome"]
                computed = event.get("computed_prompt_tokens")
                need(event["reason"] == "abort" and reason in ("expired_waiting", "expired_running", *EARLY_STOPS, *RESCUE_STOPS)
                     and type(computed) is int and 0 <= computed <= prompt[0]
                     and (not count or computed == prompt[0])
                     and (reason != "expired_waiting" or not count and computed == 0)
                     and (reason not in EARLY_STOPS or 0 < count < self.row["target"]),
                     "invalid Ours artifact termination receipt")
                self.row.update(policy_outcome=reason, prompt_tokens=computed)

    def finalize(self):
        need(not self.pending and self.prompt is not None, "incomplete or missing Anew receipt")
        if self.row["finish_reason"] == "abort":
            self.row.setdefault("policy_outcome", "engine_abort")
            return False
        need(self.row["finish_reason"] in ("stop", "length")
             and self.row["output_tokens"] == self.row["target"], "Anew did not reach the exact target")
        self.row["prompt_tokens"], self.row["prompt_token_sha256"] = self.prompt
        return True


async def replay(url, model, main, warmup, manifest, out, *, anew_inputs=None, anew_policy="jitserve"):
    import aiohttp

    def now():
        return time.monotonic()

    roots = []
    cutoff = math.inf
    origin = wall = None
    timeout = aiohttp.ClientTimeout(total=None, connect=15)
    # No client-side queueing or reuse of idle sockets. In a fan-out stage,
    # a short sibling's connection can hit the server keepalive timeout
    # exactly when the next stage starts after the slow sibling finishes.
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=0, force_close=True)
    ) as session:
        async def run_root(job, stages, phase):
            cid = job["collection_id"]
            rtype = int(job.get("request_type", 2))
            ttft_slo, tbt_slo, ttlt_slo = job["received_slo"]
            planned = origin + job["arrival_offset_seconds"] if phase == "main" else now()
            await asyncio.sleep(max(0, planned - now()))
            if now() >= cutoff:
                return
            if rtype == 2:
                budget = ttlt_slo * len(stages)
            elif rtype == 1:
                budget = ttlt_slo
            else:
                # Latency request: upper-bound deadline without leaking oracle output_tokens;
                # actual SLO attainment checks strict TTFT <= ttft_slo and TPOT <= tbt_slo.
                budget = max(ttlt_slo, ttft_slo + stages[0][0]["generation_cap"] * tbt_slo)
            chain = f"v1-{manifest['seed']}-{phase}-{cid}"
            deadline = planned + budget
            deadline_unix = wall + (deadline - origin) if phase == "main" else time.time() + budget
            root = dict(collection_id=cid, chain_id=chain, task_id=job["task_id"],
                        phase=phase, domain=job["domain"], topology=job["stage_widths"],
                        request_type=rtype, slo_tier=int(job.get("slo_tier", (cid % 4) + 1)),
                        received_slo=list(job["received_slo"]),
                        planned=planned, start=now(), deadline=deadline, stages=[],
                        status="RUNNING")
            roots.append(root)

            async def run_member(sid, member, row):
                started = now()
                if started >= cutoff:
                    raise asyncio.CancelledError
                row["start"] = started
                if anew_inputs is None or anew_policy == "ours":
                    native = build_payload(
                        model, chain, stages, job["domain"], sid, member, deadline_unix,
                        request_type=rtype, ttft_slo=(ttft_slo if rtype == 0 else None),
                        tbt_slo=(tbt_slo if rtype == 0 else None),
                        ttft_deadline=(deadline_unix - budget + ttft_slo if rtype == 0 else None),
                    )

                if anew_inputs is None:
                    payload = native
                    stream = Stream(row)
                else:
                    entry = stages[sid][member]
                    payload = dict(
                        request_info=dict(
                            request_type=rtype, collection_id=cid, stage_id=sid, request_id=member,
                            deadline=ttlt_slo, prompt=entry["prompt"],
                            input_len=anew_inputs[entry["prompt_sha256"]], output_len=1024,
                            state=entry.get("state", ""),
                        ),
                        slo_constraint=job["received_slo"],
                        stream=True, target_output_length=entry["output_tokens"],
                        sampling_params=dict(temperature=0, top_k=1, seed=42 + member + 100 * sid,
                                             max_tokens=entry["generation_cap"], ignore_eos=True, n=1),
                    )
                    if rtype == 2:
                        payload["num_stages"] = len(stages)
                        payload["requests_per_stage"] = job["stage_widths"]
                        payload["served_time"] = started - planned
                    if anew_policy == "ours":
                        # Only the public scheduling contract crosses into the planner.
                        payload["ours1"] = native["vllm_xargs"]["ours1"]
                    stream = AnewStream(row)
                async with session.post(url, json=payload) as res:
                    if res.status != 200:
                        body = (await res.content.read(256)).decode(errors="replace")
                        if anew_inputs is not None and res.status == 503 and "dropped by admission control" in body:
                            row["policy_outcome"] = "admission_drop"
                            return
                        raise ValueError(f"HTTP {res.status}: {body}")
                    chunks = res.content if anew_inputs is None else res.content.iter_any()
                    async for line in chunks:
                        stamp = now()
                        if stamp >= cutoff:
                            raise asyncio.CancelledError
                        stream.feed(line, stamp)
                if stream.finalize() is False:
                    return
                row["end"] = now()

            try:
                for sid, stage in enumerate(stages):
                    if now() >= cutoff:
                        root["status"] = "CENSORED"
                        return
                    entries = [
                        dict(member=i, prompt_sha256=e["prompt_sha256"], cap=e["generation_cap"],
                             target=e["output_tokens"], output_tokens=0, prompt_tokens=None,
                             first_token=None, start=None, end=None, finish_reason=None)
                        for i, e in enumerate(stage)
                    ]
                    root["stages"].append(entries)
                    async with asyncio.TaskGroup() as group:
                        for i, row in enumerate(entries):
                            group.create_task(run_member(sid, i, row))
                    # An internally canceled member may not propagate from a
                    # TaskGroup; never translate that into a completed barrier.
                    if any(row.get("policy_outcome") for row in entries):
                        root["status"] = "TERMINATED"
                        return
                    if any(row["end"] is None or row["end"] >= cutoff for row in entries):
                        root["status"] = "CENSORED"
                        return
                root["status"] = "COMPLETE"
            except asyncio.CancelledError:
                root["status"] = "CENSORED"
                raise
            except Exception as exc:
                root.update(status="ERROR", error=repr(exc))
                raise
            finally:
                root["end"] = now()

        try:
            for job, stages in warmup:
                await asyncio.wait_for(run_root(job, stages, "warmup"), timeout=180)
            origin, wall = now(), time.time()
            cutoff = origin + manifest["window_seconds"]
            dump(out / "START.json", dict(origin=origin, cutoff=cutoff, **manifest))
            pending = [asyncio.create_task(run_root(j, s, "main")) for j, s in main]
            try:
                done, _ = await asyncio.wait(pending, timeout=max(0, cutoff - now()),
                                             return_when=asyncio.FIRST_EXCEPTION)
                for task in done:
                    if not task.cancelled():
                        task.result()
                if not manifest["smoke"]:
                    await asyncio.sleep(max(0, cutoff - now()))
            finally:
                for task in pending:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            dump(out / "ROOTS.json", roots)

    return summarize(manifest, roots, cutoff)


POLICY_OUTCOMES = (*EARLY_STOPS, "expired_running", "expired_waiting", *RESCUE_STOPS,
                   "admission_drop", "engine_abort")


def outcome(root, rows, cutoff, timely):
    # One mutually exclusive root reason; member-level reasons remain in ROOTS.
    reasons = {r["policy_outcome"] for r in rows if r.get("policy_outcome")}
    need(reasons.issubset(POLICY_OUTCOMES), "unknown policy outcome")
    if reasons.intersection(EARLY_STOPS):
        need(root.get("request_type") == 1 and len(rows) == 1, "invalid early-stop request type")
    if reasons:
        need(root["status"] != "COMPLETE", "policy termination scored as complete")
        return next(reason for reason in POLICY_OUTCOMES if reason in reasons)
    need(root["status"] != "TERMINATED", "missing policy termination receipt")
    if timely:
        return "timely"
    if root["status"] == "COMPLETE" and root["end"] < cutoff:
        return "slo_miss"
    if root.get("request_type") == 0:
        first = rows[0]["first_token"] if rows else None
        missed = (first if first is not None else cutoff) > root["planned"] + root["received_slo"][0]
    else:
        missed = root["deadline"] <= cutoff
    return "expired_at_cutoff" if missed else "window_cutoff"


def summarize(manifest, roots, cutoff):
    main = [r for r in roots if r["phase"] == "main"]
    window = manifest["window_seconds"]
    need(sorted(r["collection_id"] for r in main) == sorted(manifest["roots"]), "arrival set changed")
    if manifest["smoke"] and os.environ.get("REPLAY_REQUIRE_COMPLETE_SMOKE") == "1":
        need(all(r["status"] == "COMPLETE" and r["end"] < cutoff for r in main),
             "the frozen replay smoke must finish all its roots")
    detailed = manifest.get("accounting_version", 1) >= 2
    type_names = {0: "latency", 1: "throughput", 2: "workflow"}
    totals = defaultdict(lambda: dict(arrived=0, timely=0, complete=0, credit=0, emitted_tokens=0))
    for root in main:
        need(root["status"] in ("COMPLETE", "CENSORED", "TERMINATED"), "technical errors in root trace")
        complete = root["status"] == "COMPLETE" and root["end"] < cutoff
        rtype = int(root.get("request_type", 2))
        rows = [r for s in root["stages"] for r in s]
        if rtype == 0:
            if complete and rows:
                r0 = rows[0]
                slo = root["received_slo"]
                ttft = r0["first_token"] - root["planned"]
                out_n = r0["output_tokens"]
                tpot = ((r0["end"] - r0["first_token"]) / (out_n - 1)) if out_n > 1 else 0.0
                timely = (ttft <= slo[0]) and (tpot <= slo[1])
            else:
                timely = False
        else:
            timely = complete and root["end"] <= root["deadline"]
        credit = sum(r["prompt_tokens"] + 8 * r["output_tokens"] for r in rows) if timely else 0
        if detailed:
            reason = outcome(root, rows, cutoff, timely)
            work = sum((r["prompt_tokens"] or 0) + 8 * r["output_tokens"] for r in rows)
        keys = [
            "all",
            "depth:" + str(len(root["topology"])),
            "topology:" + ",".join(map(str, root["topology"])),
            "domain:" + root["domain"],
        ]
        if "request_type" in root:
            keys.append("type:" + type_names.get(rtype, str(rtype)))
        if "slo_tier" in root:
            keys.append("tier:" + str(root["slo_tier"]))
        for key in keys:
            values = totals[key]
            values["arrived"] += 1
            values["timely"] += timely
            values["complete"] += complete
            values["credit"] += credit
            values["emitted_tokens"] += sum(r["output_tokens"] for r in rows)
            if detailed:
                values["weighted_tokens"] = values.get("weighted_tokens", 0) + work
                breakdown = values.setdefault("outcomes", {})
                bucket = breakdown.setdefault(reason, dict(roots=0, weighted_tokens=0))
                bucket["roots"] += 1
                bucket["weighted_tokens"] += work
    for values in totals.values():
        if detailed:
            total = values["weighted_tokens"]
            values["leakage"] = 1 - values["credit"] / total if total else None
        values["credit_per_second"] = None if manifest["smoke"] else values["credit"] / window
        values["timely_rate"] = values["timely"] / values["arrived"]
    return dict(gate="PASS", manifest=manifest, metrics=dict(totals))


def recorded_requests(roots, start):
    """Verify stage barriers and separate attempted inputs from native receipts."""
    keys = set()
    attempted, finished = {}, {}
    for root in roots:
        key = (root["phase"], root["collection_id"])
        need(key not in keys and key[0] in ("main", "warmup"), "duplicate or invalid trace root")
        keys.add(key)
        complete = root["status"] == "COMPLETE"
        end_limit = start["origin"] if key[0] == "warmup" else start["cutoff"]
        need((key[0] == "main" and root["status"] in ("CENSORED", "TERMINATED")) or
             (complete and (key[0] == "main" or root["end"] <= end_limit) and
              len(root["stages"]) == len(root["topology"])),
             "invalid workflow completion")
        previous = root["start"]
        for stage_id, stage in enumerate(root["stages"]):
            need(stage_id < len(root["topology"]) and len(stage) == root["topology"][stage_id],
                 "trace stage does not match the workflow topology")
            ends = []
            for member, req in enumerate(stage):
                need(req["member"] == member and 0 <= req["output_tokens"] <= req["target"] <= req["cap"]
                     and req["target"] > 0,
                     "invalid trace member or token count")
                sent, first, end = req["start"], req["first_token"], req["end"]
                rid = (*key, stage_id, member)
                if sent is not None:
                    need(previous <= sent < end_limit, "request violated the stage barrier or cutoff")
                    attempted[rid] = (root["task_id"], req["prompt_sha256"], req["cap"], req["target"])
                if end is None:
                    need(not complete and stage_id == len(root["stages"]) - 1,
                         "successor or completion after an unfinished stage")
                    continue
                need(sent is not None and first is not None and sent <= first <= end <= root["end"]
                     and end < end_limit and req["finish_reason"] in ("stop", "length")
                     and req["output_tokens"] == req["target"]
                     and req["prompt_tokens"] > 0 and bool(req["prompt_token_sha256"]),
                     "invalid exact-length or prompt receipt")
                ends.append(end)
                finished[rid] = (req["prompt_tokens"], req["prompt_token_sha256"])
            if ends:
                previous = max(ends)
    need({cid for phase, cid in keys if phase == "warmup"} == set(start["warmup_roots"]),
         "warmup root set changed")
    return attempted, finished


def audited_trace(path):
    result, _ = read_json(path / "RESULT.json")
    roots, digest = read_json(path / "ROOTS.json")
    start, start_digest = read_json(path / "START.json")
    need(result["gate"] == "PASS", "replay gate failed")
    need(digest == result["roots_sha256"] and start_digest == result["start_sha256"],
         "changed replay trace or start receipt after scoring")
    need(all(start.get(k) == v for k, v in result["manifest"].items()) and
         start["origin"] + start["window_seconds"] == start["cutoff"],
         "start receipt does not match the measurement manifest")
    need(summarize(result["manifest"], roots, start["cutoff"])["metrics"] == result["metrics"],
         "raw root trace does not reproduce metrics")
    attempted, finished = recorded_requests(roots, start)
    return result, attempted, finished


def compare(a, b):
    x, a_input, p = audited_trace(a)
    y, b_input, q = audited_trace(b)
    need(x["manifest"] == y["manifest"], "paired arms did not replay the same frozen workload")
    common_inputs = a_input.keys() & b_input.keys()
    need(all(a_input[k] == b_input[k] for k in common_inputs), "paired attempted inputs differ")
    overlap = p.keys() & q.keys()
    need(bool(overlap) and all(p[k] == q[k] for k in overlap), "paired prompt token receipts differ")
    if x["manifest"]["smoke"]:
        need(p.keys() == q.keys(), "the smoke arms did not finish all the same requests")
    am, bm = x["metrics"]["all"], y["metrics"]["all"]
    relative = (bm["credit"] / am["credit"] - 1) if am["credit"] else None
    by_group = {}
    for label, arow in x["metrics"].items():
        if label == "all":
            continue
        brow = y["metrics"][label]
        need(arow["arrived"] == brow["arrived"], f"paired group count differs: {label}")
        by_group[label] = dict(arrived=arow["arrived"], native_timely=arow["timely"],
                               ours1_timely=brow["timely"], native_credit=arow["credit"],
                               ours1_credit=brow["credit"])
    return dict(gate="PASS", same_prompt_receipts=len(overlap), same_attempted_inputs=len(common_inputs),
                native=am, ours1=bm,
                relative_credit=relative, manifest=x["manifest"], by_group=by_group)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    op = ap.add_subparsers(dest="action", required=True)
    run = op.add_parser("run")
    run.add_argument("--study", required=True, type=Path, help="legacy frozen study root")
    run.add_argument("--workload", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--model", required=True)
    run.add_argument("--url", required=True, help="HTTP loopback server origin")
    run.add_argument("--window", type=float)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--anew-policy", choices=("jitserve", "ours", "ltr", "autellix"), default="jitserve")
    run.add_argument("--anew-tokenizer", type=Path,
                     help="use the official JITServe /generate dialect and this local tokenizer")
    pair = op.add_parser("compare")
    pair.add_argument("native", type=Path)
    pair.add_argument("ours1", type=Path)
    args = ap.parse_args()
    if args.action == "compare":
        print(json.dumps(compare(args.native, args.ours1), indent=2))
        return
    parsed = urlsplit(args.url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.username or parsed.password or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment):
        ap.error("--url must be an HTTP loopback origin")
    plan, warmup, manifest = load(args.study, args.workload, args.window, args.smoke)
    anew_inputs = None
    if args.anew_tokenizer is not None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.anew_tokenizer), local_files_only=True)
        anew_inputs = {}
        for _, stages in (*plan, *warmup):
            for stage in stages:
                for entry in stage:
                    key = entry["prompt_sha256"]
                    if key not in anew_inputs:
                        anew_inputs[key] = len(tokenizer.encode(entry["prompt"]))
    args.out.mkdir(exist_ok=False)
    endpoint = "/v1/completions" if anew_inputs is None else "/generate"
    result = asyncio.run(replay(args.url.rstrip("/") + endpoint, args.model, plan, warmup, manifest,
                                args.out, anew_inputs=anew_inputs, anew_policy=args.anew_policy))
    result["roots_sha256"] = sha((args.out / "ROOTS.json").read_bytes())
    result["start_sha256"] = sha((args.out / "START.json").read_bytes())
    dump(args.out / "RESULT.json", result)
    print(json.dumps(result["metrics"]["all"], sort_keys=True))


if __name__ == "__main__":
    main()
