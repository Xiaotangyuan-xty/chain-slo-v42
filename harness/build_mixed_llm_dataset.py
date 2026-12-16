"""Build reviewer-proof mixed LLM + multi-stage workflow study and disjoint FIT bank.

Sources:
  1. Single requests: JITServe traces/lmsys.json (lmsys-chat-1m), rendered once with
     the Llama-3.1 chat template, deduplicated by normalized text + 5-gram Jaccard < 0.80,
     and deterministically split into disjoint FIT donor (256) vs Eval + Warmup banks.
  2. Multi-stage workflows: Pristine frozen 4-domain (deepresearch, mathematics, bbh,
     pubmedqa) x 2-6 stage banks from stage112b_gpu2_mix304030_20261203_v1.

Outputs under --out-study:
  - data/replay/data/prepared/{bbh,deepresearch,math,pubmedqa,lmsys_single}_{formal,warmup}.json
  - REPLAY_FREEZE.json
  - assets/OURS1_FIT_MODEL_MIXED_V1.json (1024 workflow + 256 disjoint single-request)
  - assets/AUDIT_ZERO_LEAKAGE.json
  - cases/mix771_r{4p0,6p0,8p0,10p0}/WORKLOAD.json (7:7:1 Latency:Throughput:Workflow)
  - cases/mix111_r{2p5,3p5,4p5,5p5}/WORKLOAD.json  (1:1:1 Latency:Throughput:Workflow)
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import statistics
import unicodedata


SALT = "mixed-llm-v1-disjoint-20261216"
SYSTEM_PROMPT = "You are a helpful assistant."
CONTEXT_LIMIT = 8192
SINGLE_CAP = 1056
FIT_SINGLE_COUNT = 256
WARMUP_SINGLE_COUNT = 4
NGRAM_SIZE = 5
JACCARD_THRESHOLD = 0.80

WORKFLOW_FILES = (
    "bbh_formal.json",
    "bbh_warmup.json",
    "deepresearch_formal.json",
    "deepresearch_warmup.json",
    "math_formal.json",
    "math_warmup.json",
    "pubmedqa_formal.json",
    "pubmedqa_warmup.json",
)


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_text(text: str) -> str:
    return sha_bytes(text.encode("utf-8"))


def dump_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha_bytes(raw)


def norm_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def ngrams(text: str) -> frozenset:
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold(), re.UNICODE)
    if not words:
        return frozenset()
    if len(words) < NGRAM_SIZE:
        return frozenset([tuple(words)])
    return frozenset(tuple(words[i:i + NGRAM_SIZE]) for i in range(len(words) - NGRAM_SIZE + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def render_llama31(tok, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    bos = getattr(tok, "bos_token", None)
    if bos and rendered.startswith(bos):
        rendered = rendered[len(bos):]
    return rendered


def deduplicate_lmsys(raw_rows, tok):
    """Filter, render, and deduplicate lmsys prompts using exact hash + inverted-index 5-gram Jaccard."""
    seen_norm = set()
    kept = []
    # Inverted index over 5-grams for fast near-duplicate detection
    gram_to_indices = defaultdict(list)
    stats = Counter()

    for idx, row in enumerate(raw_rows):
        prompt = row.get("prompt", "")
        out_len = int(row.get("output_len", 0))
        if not isinstance(prompt, str) or not prompt.strip() or out_len < 1:
            stats["dropped_empty_or_zero_out"] += 1
            continue
        cap = max(SINGLE_CAP, out_len)
        if cap != SINGLE_CAP:
            stats["dropped_out_exceeds_cap"] += 1
            continue
        norm = norm_text(prompt)
        nhash = sha_text(norm)
        if nhash in seen_norm:
            stats["dropped_exact_dup"] += 1
            continue

        rendered = render_llama31(tok, prompt)
        ptok = len(tok.encode(rendered, add_special_tokens=True))
        if ptok < 1 or ptok + cap > CONTEXT_LIMIT:
            stats["dropped_context_oob"] += 1
            continue

        grams = ngrams(prompt)
        # Check candidate near-duplicates sharing >= 1 ngram
        cand_counts = Counter()
        for g in grams:
            for prev_i in gram_to_indices.get(g, ()):
                cand_counts[prev_i] += 1
        is_near_dup = False
        g_len = len(grams)
        for prev_i, overlap in cand_counts.items():
            prev_len = len(kept[prev_i]["_grams"])
            if overlap / (g_len + prev_len - overlap) >= JACCARD_THRESHOLD:
                is_near_dup = True
                break
        if is_near_dup:
            stats["dropped_near_dup"] += 1
            continue

        seen_norm.add(nhash)
        cur_idx = len(kept)
        for g in grams:
            gram_to_indices[g].append(cur_idx)
        kept.append({
            "orig_index": idx,
            "id": f"lmsys_single_{idx:05d}",
            "raw_prompt": prompt,
            "rendered_prompt": rendered,
            "prompt_sha256": sha_text(rendered),
            "norm_sha256": nhash,
            "prompt_tokens": ptok,
            "output_tokens": out_len,
            "generation_cap": cap,
            "_grams": grams,
        })
        stats["kept"] += 1
    return kept, dict(stats)


def verify_zero_leakage(fit_rows, eval_rows, warmup_rows, workflow_formal_rows):
    """Exhaustive pairwise verification of 0 ID, 0 norm hash, and 0 5-gram Jaccard >= 0.80 overlap."""
    fit_ids = {r["id"] for r in fit_rows}
    eval_ids = {r["id"] for r in eval_rows}
    warm_ids = {r["id"] for r in warmup_rows}
    assert not (fit_ids & eval_ids), "ID overlap between FIT and eval"
    assert not (fit_ids & warm_ids), "ID overlap between FIT and warmup"
    assert not (eval_ids & warm_ids), "ID overlap between eval and warmup"

    fit_nh = {r["norm_sha256"] for r in fit_rows}
    eval_nh = {r["norm_sha256"] for r in eval_rows}
    warm_nh = {r["norm_sha256"] for r in warmup_rows}
    assert not (fit_nh & eval_nh), "Normalized prompt hash overlap between FIT and eval"
    assert not (fit_nh & warm_nh), "Normalized prompt hash overlap between FIT and warmup"

    # Build inverted index on fit_rows for exact max Jaccard check
    gram_to_fit = defaultdict(list)
    for fi, fr in enumerate(fit_rows):
        for g in fr["_grams"]:
            gram_to_fit[g].append(fi)

    max_j_eval = 0.0
    max_j_warm = 0.0
    for target_name, target_rows in (("eval", eval_rows), ("warmup", warmup_rows)):
        best = 0.0
        for tr in target_rows:
            grams = tr["_grams"]
            cand = Counter()
            for g in grams:
                for fi in gram_to_fit.get(g, ()):
                    cand[fi] += 1
            for fi, ov in cand.items():
                score = ov / (len(grams) + len(fit_rows[fi]["_grams"]) - ov)
                if score > best:
                    best = score
        assert best < JACCARD_THRESHOLD, f"Leakage detected ({target_name}): max Jaccard={best:.4f}"
        if target_name == "eval":
            max_j_eval = best
        else:
            max_j_warm = best

    # Also check fit single donors against existing workflow formal stage-0 prompts
    max_j_wf = 0.0
    for wf in workflow_formal_rows:
        p = wf["replay_stages"][0][0]["prompt"]
        grams = ngrams(p)
        cand = Counter()
        for g in grams:
            for fi in gram_to_fit.get(g, ()):
                cand[fi] += 1
        for fi, ov in cand.items():
            score = ov / (len(grams) + len(fit_rows[fi]["_grams"]) - ov)
            if score > max_j_wf:
                max_j_wf = score
    assert max_j_wf < JACCARD_THRESHOLD, f"Leakage vs workflow formal: max Jaccard={max_j_wf:.4f}"

    return {
        "gate": "PASS",
        "fit_single_count": len(fit_rows),
        "eval_single_count": len(eval_rows),
        "warmup_single_count": len(warmup_rows),
        "id_overlap": 0,
        "norm_hash_overlap": 0,
        "max_jaccard_fit_vs_eval": round(max_j_eval, 6),
        "max_jaccard_fit_vs_warmup": round(max_j_warm, 6),
        "max_jaccard_fit_vs_workflow_formal": round(max_j_wf, 6),
        "threshold": JACCARD_THRESHOLD,
    }


def to_prepared_single_task(row):
    return {
        "id": row["id"],
        "dataset": "mixed_llm_lmsys_v1",
        "domain": "lmsys_single",
        "kind": "single",
        "source_dataset": "lmsys/lmsys-chat-1m",
        "source_domain": "lmsys_single",
        "source_id": str(row["orig_index"]),
        "source_split": "jitserve_lmsys_trace",
        "source_task_id": row["id"],
        "frozen_replay": True,
        "stage_widths": [1],
        "generation_caps": [row["generation_cap"]],
        "public_content_sha256": row["norm_sha256"],
        "replay_stages": [[{
            "prompt": row["rendered_prompt"],
            "prompt_sha256": row["prompt_sha256"],
            "generation_cap": row["generation_cap"],
            "output_tokens": row["output_tokens"],
            "actual_engine_output_tokens": row["output_tokens"],
            "prompt_tokens": row["prompt_tokens"],
            "state": "",
        }]],
    }


def to_fit_single_record(row):
    return {
        "id": f"fit_{row['id']}",
        "domain": "lmsys_single",
        "topology": [1],
        "pattern": "single_request",
        "source": "lmsys_disjoint_fit_v1",
        "stages": [{
            "inputs": [row["prompt_tokens"]],
            "outputs": [row["output_tokens"]],
        }],
    }


def generate_mixed_workload(
    *,
    ratio_tuple,
    rate_roots_s: float,
    horizon_s: float,
    seed: int,
    eval_singles,
    warmup_singles,
    workflow_formal_by_domain,
    workflow_warmup_rows,
    wf_fixed_20s: bool = False,
):
    """Generate a 1800s Poisson arrival workload with exact type ratio and balanced 4-tier SLOs."""
    rL, rT, rW = ratio_tuple
    rng = random.Random(seed)

    # Generate Poisson arrival offsets on [0, horizon_s)
    arrivals = []
    t = 0.0
    while True:
        t += rng.expovariate(rate_roots_s)
        if t >= horizon_s:
            break
        arrivals.append(t)
    n_total = len(arrivals)

    # Exact stratified type assignment in shuffled blocks of (rL + rT + rW) so ratio holds in every sub-window (e.g. 600s and 1800s)
    block = [0] * rL + [1] * rT + [2] * rW
    req_types = []
    while len(req_types) < n_total:
        b = list(block)
        rng.shuffle(b)
        req_types.extend(b)
    req_types = req_types[:n_total]

    # Balanced round-robin pools (shuffled deterministically) for singles and 4 workflow domains
    single_pool = list(eval_singles)
    rng.shuffle(single_pool)
    single_cursor = 0

    wf_domains = sorted(workflow_formal_by_domain.keys())
    wf_pools = {}
    wf_cursors = {d: 0 for d in wf_domains}
    for d in wf_domains:
        pool = list(workflow_formal_by_domain[d])
        rng.shuffle(pool)
        wf_pools[d] = pool
    wf_dom_order = []
    while len(wf_dom_order) < n_total:
        b = list(wf_domains)
        rng.shuffle(b)
        wf_dom_order.extend(b)
    wf_dom_cursor = 0

    # Assign collection_id so tier = (collection_id % 4 + 1) is balanced WITHIN each request type!
    # We keep per-type tier counters and pick the smallest unused collection_id with the target mod 4.
    next_cid_by_mod = {0: 0, 1: 1, 2: 2, 3: 3}
    tier_cursor_by_type = {0: 0, 1: 0, 2: 0}

    main_jobs = []
    for offset, rtype in zip(arrivals, req_types):
        mod = tier_cursor_by_type[rtype] % 4
        tier_cursor_by_type[rtype] += 1
        cid = next_cid_by_mod[mod]
        next_cid_by_mod[mod] += 4
        tier = (cid % 4) + 1
        assert tier == mod + 1

        if rtype in (0, 1):
            task = single_pool[single_cursor % len(single_pool)]
            single_cursor += 1
            slo = [round(0.8 * tier, 6), round(0.08 * tier, 6), round(8.0 * tier, 6)]
            main_jobs.append({
                "collection_id": cid,
                "arrival_offset_seconds": offset,
                "request_type": rtype,
                "request_type_name": "latency" if rtype == 0 else "throughput",
                "slo_tier": tier,
                "received_slo": slo,
                "task_id": task["id"],
                "domain": task["domain"],
                "kind": task["kind"],
                "source_domain": task["source_domain"],
                "stage_widths": list(task["stage_widths"]),
            })
        else:
            dom = wf_dom_order[wf_dom_cursor]
            wf_dom_cursor += 1
            pool = wf_pools[dom]
            task = pool[wf_cursors[dom] % len(pool)]
            wf_cursors[dom] += 1
            wf_tier = 1 if wf_fixed_20s else tier
            slo = [round(2.0 * wf_tier, 6), round(0.1 * wf_tier, 6), round(20.0 * wf_tier, 6)]
            main_jobs.append({
                "collection_id": cid,
                "arrival_offset_seconds": offset,
                "request_type": 2,
                "request_type_name": "workflow",
                "slo_tier": wf_tier,
                "received_slo": slo,
                "task_id": task["id"],
                "domain": task["domain"],
                "kind": task["kind"],
                "source_domain": task["source_domain"],
                "stage_widths": list(task["stage_widths"]),
            })

    # Build warmup: 2 latency + 2 throughput + 4 workflows (one per domain)
    warmup_jobs = []
    w_cid = 900000
    for idx, task in enumerate(warmup_singles[:4]):
        rtype = 0 if idx < 2 else 1
        warmup_jobs.append({
            "collection_id": w_cid,
            "arrival_offset_seconds": 0.0,
            "request_type": rtype,
            "request_type_name": "latency" if rtype == 0 else "throughput",
            "slo_tier": 4,
            "received_slo": [3.2, 0.32, 32.0],
            "task_id": task["id"],
            "domain": task["domain"],
            "kind": task["kind"],
            "source_domain": task["source_domain"],
            "stage_widths": list(task["stage_widths"]),
        })
        w_cid += 1
    seen_wdom = set()
    for task in workflow_warmup_rows:
        if task["domain"] in seen_wdom:
            continue
        seen_wdom.add(task["domain"])
        warmup_jobs.append({
            "collection_id": w_cid,
            "arrival_offset_seconds": 0.0,
            "request_type": 2,
            "request_type_name": "workflow",
            "slo_tier": 1 if wf_fixed_20s else 4,
            "received_slo": [2.0, 0.1, 20.0] if wf_fixed_20s else [8.0, 0.4, 80.0],
            "task_id": task["id"],
            "domain": task["domain"],
            "kind": task["kind"],
            "source_domain": task["source_domain"],
            "stage_widths": list(task["stage_widths"]),
        })
        w_cid += 1

    return {
        "schema": "mixed_llm_workflow_v1_wf20fixed" if wf_fixed_20s else "mixed_llm_workflow_v1",
        "H": horizon_s,
        "N": len(main_jobs),
        "rate": rate_roots_s,
        "seed": seed,
        "ratio": {"latency": rL, "throughput": rT, "workflow": rW},
        "arrival_law": "poisson",
        "SLO": {
            "latency": "[0.8, 0.08, 8.0] * (collection_id % 4 + 1) (strict TTFT & TPOT)",
            "throughput": "[0.8, 0.08, 8.0] * (collection_id % 4 + 1) (E2E <= 8*t)",
            "workflow": (
                "[2.0, 0.1, 20.0] fixed (E2E <= 20*num_stages, aligned with JITServe paper §6.1)"
                if wf_fixed_20s else
                "[2.0, 0.1, 20.0] * (collection_id % 4 + 1) (E2E <= 20*t*num_stages)"
            ),
        },
        "warmup": warmup_jobs,
        "main": main_jobs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmsys-json", type=Path, required=True)
    ap.add_argument("--stage112b-study", type=Path, required=True)
    ap.add_argument("--base-fit", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-study", type=Path, required=True)
    ap.add_argument("--horizon", type=float, default=1800.0)
    ap.add_argument("--wf-fixed-20s", action="store_true",
                    help="Fix workflow SLO to [2.0, 0.1, 20.0] per stage (20*num_stages, no tier multiplier)")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    raw_lmsys = json.loads(args.lmsys_json.read_text(encoding="utf-8"))
    kept, dedup_stats = deduplicate_lmsys(raw_lmsys, tok)
    print("DEDUP_STATS:", json.dumps(dedup_stats))
    assert len(kept) >= FIT_SINGLE_COUNT + WARMUP_SINGLE_COUNT + 500, f"Too few unique lmsys rows: {len(kept)}"

    # Deterministic hash ordering for disjoint split
    kept.sort(key=lambda r: hashlib.sha256(f"{SALT}:{r['id']}:{r['norm_sha256']}".encode()).hexdigest())
    fit_rows = kept[:FIT_SINGLE_COUNT]
    warmup_rows = kept[FIT_SINGLE_COUNT:FIT_SINGLE_COUNT + WARMUP_SINGLE_COUNT]
    eval_rows = kept[FIT_SINGLE_COUNT + WARMUP_SINGLE_COUNT:]

    # Load and copy pristine stage112b workflow files
    out_study = args.out_study.resolve()
    prep_dir = out_study / "data/replay/data/prepared"
    prep_dir.mkdir(parents=True, exist_ok=True)
    src_prep = args.stage112b_study / "data/replay/data/prepared"
    src_freeze = json.loads((args.stage112b_study / "REPLAY_FREEZE.json").read_text())

    freeze_files = {}
    wf_formal_all = []
    wf_formal_by_domain = defaultdict(list)
    wf_warmup_all = []
    for fname in WORKFLOW_FILES:
        src = src_prep / fname
        dst = prep_dir / fname
        raw = src.read_bytes()
        rel = f"data/replay/data/prepared/{fname}"
        assert sha_bytes(raw) == src_freeze["files"][rel], f"Source workflow freeze mismatch: {fname}"
        dst.write_bytes(raw)
        freeze_files[rel] = sha_bytes(raw)
        rows = json.loads(raw)
        if fname.endswith("_formal.json"):
            wf_formal_all.extend(rows)
            for row in rows:
                wf_formal_by_domain[row["domain"]].append(row)
        else:
            wf_warmup_all.extend(rows)

    # Exhaustive zero-leakage audit
    audit = verify_zero_leakage(fit_rows, eval_rows, warmup_rows, wf_formal_all)
    audit["dedup_stats"] = dedup_stats
    audit["fit_single_prompt_len_mean"] = round(statistics.mean(r["prompt_tokens"] for r in fit_rows), 2)
    audit["fit_single_output_len_mean"] = round(statistics.mean(r["output_tokens"] for r in fit_rows), 2)
    audit["eval_single_prompt_len_mean"] = round(statistics.mean(r["prompt_tokens"] for r in eval_rows), 2)
    audit["eval_single_output_len_mean"] = round(statistics.mean(r["output_tokens"] for r in eval_rows), 2)
    dump_json(out_study / "assets/AUDIT_ZERO_LEAKAGE.json", audit)
    print("ZERO_LEAKAGE_AUDIT:", json.dumps(audit))

    # Write prepared single-request formal + warmup banks
    eval_prepared = [to_prepared_single_task(r) for r in eval_rows]
    warm_prepared = [to_prepared_single_task(r) for r in warmup_rows]
    freeze_files["data/replay/data/prepared/lmsys_single_formal.json"] = dump_json(
        prep_dir / "lmsys_single_formal.json", eval_prepared
    )
    freeze_files["data/replay/data/prepared/lmsys_single_warmup.json"] = dump_json(
        prep_dir / "lmsys_single_warmup.json", warm_prepared
    )

    # Build expanded frozen FIT bank (1024 workflow + 256 disjoint single-request)
    base_fit = json.loads(args.base_fit.read_text(encoding="utf-8"))
    base_fit_sha = sha_bytes(args.base_fit.read_bytes())
    expanded_fit = dict(base_fit)
    expanded_fit["schema"] = "ours1_fit_mixed_v1"
    expanded_fit["single_inputs_include_special_tokens"] = True
    expanded_fit["base_fit_sha256"] = base_fit_sha
    expanded_fit["domains"] = list(base_fit.get("domains", [])) + ["lmsys_single"]
    expanded_fit["records"] = list(base_fit["records"]) + [to_fit_single_record(r) for r in fit_rows]
    expanded_fit["record_count"] = len(expanded_fit["records"])
    expanded_fit["single_request_record_count"] = len(fit_rows)
    expanded_fit["workflow_record_count"] = len(base_fit["records"])
    fit_sha = dump_json(out_study / "assets/OURS1_FIT_MODEL_MIXED_V1.json", expanded_fit)

    # Write REPLAY_FREEZE.json
    freeze = {
        "gate": "PASS",
        "schema": "mixed_llm_replay_freeze_v1",
        "stage112b_source": str(args.stage112b_study),
        "lmsys_source": str(args.lmsys_json),
        "expanded_fit_sha256": fit_sha,
        "files": freeze_files,
    }
    dump_json(out_study / "REPLAY_FREEZE.json", freeze)

    # Build lookup of exact weighted tokens per task for reporting offered load
    task_stats = {}
    for t in eval_prepared + wf_formal_all:
        stages = t["replay_stages"]
        calls = sum(len(s) for s in stages)
        pin = sum(e.get("prompt_tokens") or len(tok.encode(e["prompt"], add_special_tokens=True)) for s in stages for e in s)
        pout = sum(e["output_tokens"] for s in stages for e in s)
        task_stats[t["id"]] = (calls, pin, pout, pin + 8 * pout)

    # Generate Suite A (7:7:1) and Suite B (1:1:1) workloads
    suites = [
        ("mix771", (7, 7, 1), [(4.0, "4p0", 2026121604), (6.0, "6p0", 2026121606), (8.0, "8p0", 2026121608), (10.0, "10p0", 2026121610)]),
        ("mix111", (1, 1, 1), [(2.5, "2p5", 2026121625), (3.5, "3p5", 2026121635), (4.5, "4p5", 2026121645), (5.5, "5p5", 2026121655)]),
    ]
    summary = []
    for prefix, ratio, points in suites:
        for rate, tag, seed in points:
            wl = generate_mixed_workload(
                ratio_tuple=ratio,
                rate_roots_s=rate,
                horizon_s=args.horizon,
                seed=seed,
                eval_singles=eval_prepared,
                warmup_singles=warm_prepared,
                workflow_formal_by_domain=wf_formal_by_domain,
                workflow_warmup_rows=wf_warmup_all,
                wf_fixed_20s=args.wf_fixed_20s,
            )
            cases_root = "cases_wf20fixed" if args.wf_fixed_20s else "cases"
            case_dir = out_study / cases_root / f"{prefix}_r{tag}"
            wl_sha = dump_json(case_dir / "WORKLOAD.json", wl)
            tc = Counter(j["request_type_name"] for j in wl["main"])
            tier_by_type = {
                tn: dict(sorted(Counter(j["slo_tier"] for j in wl["main"] if j["request_type_name"] == tn).items()))
                for tn in ("latency", "throughput", "workflow")
            }
            tot_calls = sum(task_stats[j["task_id"]][0] for j in wl["main"])
            tot_out = sum(task_stats[j["task_id"]][2] for j in wl["main"])
            tot_w = sum(task_stats[j["task_id"]][3] for j in wl["main"])
            wf_w = sum(task_stats[j["task_id"]][3] for j in wl["main"] if j["request_type"] == 2)
            row = {
                "case": f"{prefix}_r{tag}",
                "rate_roots_s": rate,
                "N": wl["N"],
                "counts": dict(tc),
                "tier_by_type": tier_by_type,
                "offered_calls_s": round(tot_calls / args.horizon, 2),
                "offered_out_tok_s": round(tot_out / args.horizon, 1),
                "offered_weighted_tok_s": round(tot_w / args.horizon, 1),
                "workflow_weighted_pct": round(wf_w / max(1, tot_w) * 100.0, 1),
                "sha256": wl_sha[:12],
            }
            summary.append(row)
            print("BUILT_CASE:", json.dumps(row))
    dump_json(out_study / "CASES_SUMMARY.json", summary)
    print("MIXED_STUDY_BUILD_PASS")


if __name__ == "__main__":
    main()
