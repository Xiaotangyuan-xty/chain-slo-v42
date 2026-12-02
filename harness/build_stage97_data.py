"""Build 100%-public stage97 formal, warmup, and ~1024-record multi-topology FIT splits."""
import copy
import hashlib
import json
import re
import tarfile
import unicodedata
import zipfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from workloads import (
    CAPS_BY_DEPTH, CONTEXT_TOKENS, DOMAIN_FOR_KIND, FORMAL_TOPOLOGIES,
    cap_for, render_prompt, sha, stage_prompts,
)

SALT = 'stage97-anew-vs-ours-fixed-20261201-v1'
FORMAL_PER_KIND = 128
WARMUP_PER_KIND = 4
NGRAM_SIZE = 5
NGRAM_JACCARD_THRESHOLD = 0.80
MATHQA_TEST_MEMBER_SHA256 = 'dfe7bc4691caf26842ccd4cf14e8f978327bab4f2989e0b076a4e6b38a9371d1'
PUBMED_LABELS = {'yes': 1, 'no': 2, 'maybe': 3}

BBH_FORMAL_TASKS = (
    'logical_deduction_five_objects',
    'date_understanding',
    'tracking_shuffled_objects_five_objects',
    'reasoning_about_colored_objects',
)
BBH_FIT_TASKS = (
    'logical_deduction_three_objects',
    'logical_deduction_seven_objects',
    'tracking_shuffled_objects_three_objects',
    'tracking_shuffled_objects_seven_objects',
    'penguins_in_a_table',
    'temporal_sequences',
    'disambiguation_qa',
    'geometric_shapes',
    'hyperbaton',
    'salient_translation_error_detection',
    'snarks',
)

# 27 common workflow topologies summing to 256 records per domain (= 1024 total).
FIT_TOPOLOGY_COUNTS = (
    # Core 4-stage topologies (higher density for kNN k=32): 124 per domain
    ([1, 1, 1, 1], 20, 'sequential_4stage'),
    ([1, 2, 1, 1], 20, 'plan_map2_merge_verify'),
    ([1, 3, 1, 1], 20, 'plan_map3_merge_verify'),
    ([2, 2, 1, 1], 24, 'debate2_audit_synth_verify'),
    ([3, 2, 1, 1], 24, 'tot3_audit_synth_verify'),
    ([4, 2, 1, 1], 16, 'wide4_audit_synth_verify'),
    # 2-stage Best-of-N / Draft-Refine: 30 per domain
    ([1, 1], 6, 'chain_2stage'),
    ([2, 1], 6, 'bon2_judge'),
    ([3, 1], 6, 'bon3_judge'),
    ([4, 1], 6, 'bon4_judge'),
    ([6, 1], 6, 'bon6_judge'),
    # 3-stage CoT / Map-Reduce / ToT: 40 per domain
    ([1, 1, 1], 6, 'chain_3stage'),
    ([1, 2, 1], 6, 'plan_map2_merge'),
    ([1, 3, 1], 6, 'plan_map3_merge'),
    ([1, 4, 1], 6, 'plan_map4_merge'),
    ([2, 2, 1], 8, 'debate2_3stage'),
    ([3, 2, 1], 8, 'tot3_3stage'),
    # Other common 4-stage DAGs: 24 per domain
    ([1, 4, 1, 1], 6, 'plan_map4_merge_verify'),
    ([2, 3, 1, 1], 6, 'debate2_critique3_synth'),
    ([3, 3, 1, 1], 6, 'tot3_critique3_synth'),
    ([2, 1, 2, 1], 6, 'hourglass_refine'),
    # 5-stage workflows: 12 per domain
    ([1, 1, 1, 1, 1], 6, 'chain_5stage'),
    ([1, 2, 1, 2, 1], 6, 'iter_branch_reflect_5stage'),
    # 6-stage DeepResearch / Search-Reflect DAGs: 26 per domain
    ([1, 1, 1, 1, 1, 1], 8, 'chain_6stage_react'),
    ([1, 2, 1, 1, 1, 1], 6, 'search2_reflect_6stage'),
    ([1, 1, 1, 2, 1, 1], 6, 'search_followup2_6stage'),
    ([1, 3, 1, 1, 1, 1], 6, 'search3_reflect_6stage'),
)
assert sum(cnt for _, cnt, _ in FIT_TOPOLOGY_COUNTS) == 256


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def nfkc(value):
    if isinstance(value, str):
        return unicodedata.normalize('NFKC', value)
    if isinstance(value, list):
        return [nfkc(x) for x in value]
    if isinstance(value, dict):
        return {k: nfkc(v) for k, v in value.items()}
    return value


def public_hash(task):
    return hashlib.sha256(canonical(nfkc(task['input'])).encode()).hexdigest()


def _text_values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield str(value)
    elif isinstance(value, list):
        for item in value:
            yield from _text_values(item)
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from _text_values(value[key])


def token_ngrams(task):
    text = ' '.join(_text_values(task['input']))
    words = re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold(), re.UNICODE)
    if not words:
        return set()
    if len(words) < NGRAM_SIZE:
        return {tuple(words)}
    return {tuple(words[i:i + NGRAM_SIZE]) for i in range(len(words) - NGRAM_SIZE + 1)}


def max_jaccard(grams, pool_grams):
    best = 0.0
    for other in pool_grams:
        inter = len(grams & other)
        if not inter:
            continue
        score = inter / (len(grams) + len(other) - inter)
        if score > best:
            best = score
    return round(best, 8)


def make_task(task_id, kind, source_domain, source_id, source_dataset, source_split, public_input, answer):
    return {
        'id': task_id,
        'kind': kind,
        'domain': DOMAIN_FOR_KIND[kind],
        'dataset': 'stage97_public_benchmarks_v1',
        'source_task_id': task_id,
        'source_id': str(source_id),
        'source_domain': source_domain,
        'source_dataset': source_dataset,
        'source_split': source_split,
        'input': public_input,
        'stage_widths': [3, 2, 1, 1],
        '_answer': answer,
    }


def _caps_for_depth(kind, depth):
    by_depth = CAPS_BY_DEPTH[depth]
    return list(by_depth.get(kind, by_depth['default']))


def token_upper_bound(task, widths, tok):
    probe = copy.deepcopy(task)
    probe['stage_widths'] = list(widths)
    probe['generation_caps'] = _caps_for_depth(task['kind'], len(widths))
    history = []
    worst = 0
    for sid, width in enumerate(widths):
        prompts = stage_prompts(probe, sid, history, None)
        cap = cap_for(probe, sid, 0)
        # Actual prompt token length + worst-case future prior output cap added across kept stages.
        start = 0 if sid <= 3 else max(0, sid - 2)
        prior_tokens = sum(widths[p] * cap_for(probe, p, 0) for p in range(start, sid))
        for p in prompts:
            tok_len = len(tok.encode(render_prompt(probe, p)).ids)
            worst = max(worst, tok_len + prior_tokens + cap)
        history.append(['' for _ in range(width)])
    return worst


def _load_gsm8k(path, split_name):
    rows = []
    for idx, line in enumerate(path.read_text().splitlines()):
        raw = json.loads(line)
        tid = f'gsm8k_{split_name}_{idx}'
        try:
            ans = Decimal(raw['answer'].rsplit('####', 1)[1].strip().replace(',', ''))
            if not ans.is_finite():
                continue
        except (InvalidOperation, IndexError):
            continue
        rows.append(make_task(
            tid, 'math', 'math', tid, 'openai/gsm8k', split_name,
            {'question': raw['question'], 'task_type': 'numeric'},
            {'answer': str(ans)},
        ))
    return rows


def _load_mathqa(zip_path, member_name, split_name, categories):
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        data = json.loads(zf.read(member_name))
    mapping = {'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5}
    for idx, raw in enumerate(data):
        cat = raw.get('category', '')
        if categories is not None and cat not in categories:
            continue
        correct = str(raw.get('correct', '')).strip().lower()
        if correct not in mapping:
            continue
        tid = f'mathqa_{split_name}_{cat}_{idx}'
        question = (
            raw['Problem'].strip() + '\n\nOptions:\n' + raw['options'].strip()
            + '\n\nReturn the NUMBER of the correct option: a=1, b=2, c=3, d=4, e=5. '
            'The final numeric answer must be the option number, not the physical quantity.'
        )
        rows.append(make_task(
            tid, 'math', 'mathqa', tid, 'allenai/math_qa', split_name,
            {'question': question, 'task_type': 'numeric'},
            {'answer': mapping[correct], 'correct_letter': correct, 'category': cat},
        ))
    return rows


def _parse_bbh_options(text):
    letters = re.findall(r'\(([A-Z])\)', text)
    if not letters:
        return None
    unique = []
    seen = set()
    for ch in letters:
        if ch not in seen:
            seen.add(ch)
            unique.append(ch)
    expected = [chr(ord('A') + i) for i in range(len(unique))]
    if unique != expected or len(unique) < 2:
        return None
    return unique


def _load_bbh(tar_path, task_names, split_label):
    rows = []
    target_set = set(task_names)
    with tarfile.open(tar_path, 'r:gz') as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.name.endswith('.json') or '/bbh/' not in member.name:
                continue
            stem = Path(member.name).stem
            if stem not in target_set:
                continue
            examples = json.loads(tf.extractfile(member).read())['examples']
            for idx, ex in enumerate(examples):
                tgt = ex['target'].strip()
                m = re.fullmatch(r'\(([A-Z])\)', tgt)
                opts = _parse_bbh_options(ex['input'])
                if not m or not opts or m.group(1) not in opts:
                    continue
                code = opts.index(m.group(1)) + 1
                mapping_str = ', '.join(f'({ch})={i + 1}' for i, ch in enumerate(opts))
                question = (
                    ex['input'].strip()
                    + f'\n\nReturn the integer label code of the unique correct option ({mapping_str}).'
                )
                tid = f'bbh_{stem}_{idx}'
                rows.append(make_task(
                    tid, 'bbh', f'bbh_{stem}', f'{stem}:{idx}',
                    f'suzgunmirac/BIG-Bench-Hard/{stem}', split_label,
                    {'question': question, 'task_type': 'label', 'valid_answers': list(range(1, len(opts) + 1))},
                    {'answer': code, 'target_letter': tgt, 'bbh_task': stem},
                ))
    return rows


def _load_pubmedqa_labeled(json_path):
    rows = []
    data = json.loads(json_path.read_text())
    for pmid, raw in sorted(data.items()):
        dec = raw.get('final_decision')
        if dec not in PUBMED_LABELS:
            continue
        question = (
            'Biomedical research question:\n' + raw['QUESTION'].strip()
            + '\n\nAbstract evidence (conclusion withheld):\n' + '\n\n'.join(raw['CONTEXTS'])
            + '\n\nDecide using this evidence: yes=1, no=2, maybe/insufficient evidence=3.'
        )
        rows.append(make_task(
            f'pubmedqa_pqal_{pmid}', 'pubmedqa', 'pubmedqa', str(pmid),
            'pubmedqa/pubmedqa/ori_pqal', 'pqa_labeled',
            {'question': question, 'task_type': 'label', 'valid_answers': [1, 2, 3]},
            {'answer': PUBMED_LABELS[dec], 'source_label': dec},
        ))
    return rows


def _load_pubmedqa_unlabeled(parquet_path, limit=3000):
    t = pq.read_table(parquet_path)
    rows = []
    # Deterministic subsample across parquet to keep build fast while spanning broad abstracts.
    step = max(1, t.num_rows // limit)
    for idx in range(0, t.num_rows, step):
        if len(rows) >= limit:
            break
        pubid = str(t['pubid'][idx].as_py())
        q = str(t['question'][idx].as_py()).strip()
        ctx = t['context'][idx].as_py().get('contexts', [])
        if not q or not ctx:
            continue
        question = (
            'Biomedical research question:\n' + q
            + '\n\nAbstract evidence (conclusion withheld):\n' + '\n\n'.join(ctx)
            + '\n\nDecide using this evidence: yes=1, no=2, maybe/insufficient evidence=3.'
        )
        rows.append(make_task(
            f'pubmedqa_pqau_{pubid}', 'pubmedqa', 'pubmedqa_unlabeled', pubid,
            'qiaojin/PubMedQA/pqa_unlabeled', 'pqa_unlabeled',
            {'question': question, 'task_type': 'label', 'valid_answers': [1, 2, 3]},
            {},
        ))
    return rows


def _load_hotpotqa(parquet_path, split_name, limit=2500):
    t = pq.read_table(parquet_path)
    rows = []
    step = max(1, t.num_rows // limit)
    for idx in range(0, t.num_rows, step):
        if len(rows) >= limit:
            break
        hid = str(t['id'][idx].as_py())
        q = str(t['question'][idx].as_py()).strip()
        ans = str(t['answer'][idx].as_py()).strip()
        ctx = t['context'][idx].as_py()
        sf = t['supporting_facts'][idx].as_py()
        titles = ctx.get('title', [])
        sents = ctx.get('sentences', [])
        if not q or not titles or len(titles) != len(sents):
            continue
        materials = []
        for s_idx, (title, slist) in enumerate(zip(titles, sents)):
            body = ' '.join(s.strip() for s in slist if s.strip())
            materials.append({'source_id': f'DOC-{s_idx + 1} ({title})', 'title': title, 'text': body})
        full_q = (
            f'Multi-document research synthesis question: {q}\n'
            'Compare facts across the supplied Wikipedia passages, trace multi-hop evidence, '
            'cite exact source IDs, and state limitations or ambiguities if any.'
        )
        rows.append(make_task(
            f'hotpotqa_{split_name}_{hid}', 'deepresearch', 'hotpotqa_distractor', hid,
            f'hotpotqa/hotpot_qa/distractor/{split_name}', split_name,
            {'question': full_q, 'materials': materials, 'raw_question': q},
            {'answer': ans, 'supporting_titles': list(dict.fromkeys(sf.get('title', []))), 'qtype': t['type'][idx].as_py()},
        ))
    return rows


def _sort_key(task):
    return sha(f"{SALT}|{task['kind']}|{task['source_domain']}|{task['source_id']}")


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n')


def build(study_dir):
    study = Path(study_dir)
    raw = study / 'data/raw'
    tok = Tokenizer.from_file('/mnt/sda1/Meta-Llama-3.1-8B-Instruct/tokenizer.json')

    # 1. Load Formal/Warmup public candidate pools
    formal_pool = {
        'math': (
            _load_gsm8k(raw / 'gsm8k.jsonl', 'test')
            + _load_mathqa(raw / 'mathqa.zip', 'test.json', 'test', {'physics'})
        ),
        'bbh': _load_bbh(raw / 'BIG-Bench-Hard-main.tar.gz', BBH_FORMAL_TASKS, 'formal_tasks'),
        'pubmedqa': _load_pubmedqa_labeled(raw / 'pubmedqa.json'),
        'deepresearch': _load_hotpotqa(raw / 'hotpotqa_val.parquet', 'validation', limit=1200),
    }

    # 2. Select Formal (128/kind) & Warmup (8/kind = 2 per formal topology) strictly within 8192 context for ALL 4 formal topologies
    prep_rt = study / 'data/realtime/data/prepared'
    formal_tasks, warmup_tasks = {}, {}
    formal_hashes, formal_source_ids, formal_grams = set(), set(), []
    selection_summary = {}

    for kind in ('deepresearch', 'math', 'bbh', 'pubmedqa'):
        eligible = []
        skipped_ctx = 0
        for t in sorted(formal_pool[kind], key=_sort_key):
            # Must fit <= CONTEXT_TOKENS under EVERY formal 4-stage topology.
            if any(token_upper_bound(t, top, tok) > CONTEXT_TOKENS for top in FORMAL_TOPOLOGIES):
                skipped_ctx += 1
                continue
            eligible.append(t)

        if kind == 'math':
            by_src = {'math': [], 'mathqa': []}
            for t in eligible:
                by_src[t['source_domain']].append(t)
            assert len(by_src['math']) >= 68 and len(by_src['mathqa']) >= 68, {k: len(v) for k, v in by_src.items()}
            chosen_f = by_src['math'][:64] + by_src['mathqa'][:64]
            chosen_w = by_src['math'][64:68] + by_src['mathqa'][64:68]
        else:
            need = FORMAL_PER_KIND + WARMUP_PER_KIND
            assert len(eligible) >= need, (kind, len(eligible))
            chosen_f = eligible[:FORMAL_PER_KIND]
            chosen_w = eligible[FORMAL_PER_KIND:need]

        # Balance evenly across FORMAL_TOPOLOGIES (32 each for formal; 1 each for first 4 warmup).
        chosen_f.sort(key=lambda t: sha(f'{SALT}|topo|{t["id"]}'))
        for idx, t in enumerate(chosen_f):
            t['stage_widths'] = list(FORMAL_TOPOLOGIES[idx % len(FORMAL_TOPOLOGIES)])
            t['generation_caps'] = _caps_for_depth(kind, 4)
        for idx, t in enumerate(chosen_w):
            t['stage_widths'] = list(FORMAL_TOPOLOGIES[idx % len(FORMAL_TOPOLOGIES)])
            t['generation_caps'] = _caps_for_depth(kind, 4)

        formal_tasks[kind] = chosen_f
        warmup_tasks[kind] = chosen_w
        for t in chosen_f + chosen_w:
            formal_hashes.add(public_hash(t))
            formal_source_ids.add((t['source_domain'], t['source_id']))
            formal_grams.append(token_ngrams(t))

        for split, rows in (('formal', chosen_f), ('warmup', chosen_w)):
            pub_rows = [{k: v for k, v in copy.deepcopy(t).items() if k != '_answer'} for t in rows]
            for pub in pub_rows:
                pub['public_content_sha256'] = public_hash(pub)
            _dump(prep_rt / f'{kind}_{split}.json', pub_rows)
            _dump(prep_rt / f'{kind}_{split}_answers.json', {t['id']: t['_answer'] for t in rows})

        selection_summary[kind] = {
            'candidates': len(formal_pool[kind]),
            'eligible': len(eligible),
            'skipped_ctx_8192': skipped_ctx,
            'formal_count': len(chosen_f),
            'warmup_count': len(chosen_w),
            'formal_topologies': dict(Counter(str(t['stage_widths']) for t in chosen_f)),
        }

    # 3. Load STRICTLY DISJOINT public FIT pools (different splits / tasks!)
    fit_pool_raw = {
        'math': (
            _load_gsm8k(raw / 'gsm8k_train.jsonl', 'train')[:2000]
            + _load_mathqa(raw / 'mathqa.zip', 'train.json', 'train', {'physics', 'general', 'geometry', 'probability'})[:2000]
        ),
        'bbh': _load_bbh(raw / 'BIG-Bench-Hard-main.tar.gz', BBH_FIT_TASKS, 'fit_disjoint_tasks'),
        'pubmedqa': _load_pubmedqa_unlabeled(raw / 'pqa_unlabeled.parquet', limit=2000),
        'deepresearch': _load_hotpotqa(raw / 'hotpotqa_train_0.parquet', 'train', limit=2000),
    }

    fit_jobs = []
    fit_hashes = set()
    fit_source_ids = set()
    fit_max_jaccard = 0.0
    fit_topology_hist = Counter()

    for kind in ('deepresearch', 'math', 'bbh', 'pubmedqa'):
        cands = sorted(fit_pool_raw[kind], key=_sort_key)
        # Filter candidates that have zero overlap with formal/warmup & fit within 8192 under worst topology [4,2,1,1] / [1,3,1,1,1,1]
        clean = []
        if kind == 'math':
            # Interleave gsm8k train and mathqa train evenly.
            g = [t for t in cands if t['source_domain'] == 'math']
            m = [t for t in cands if t['source_domain'] == 'mathqa']
            merged = []
            for a, b in zip(g, m):
                merged.extend([a, b])
            cands = merged

        max_top = [4, 2, 1, 1]
        max_6 = [1, 3, 1, 1, 1, 1]
        for t in cands:
            if len(clean) >= 320:
                break
            h = public_hash(t)
            if h in formal_hashes or (t['source_domain'], t['source_id']) in formal_source_ids:
                continue
            if token_upper_bound(t, max_top, tok) > CONTEXT_TOKENS or token_upper_bound(t, max_6, tok) > CONTEXT_TOKENS:
                continue
            grams = token_ngrams(t)
            jac = max_jaccard(grams, formal_grams)
            if jac >= NGRAM_JACCARD_THRESHOLD:
                continue
            fit_max_jaccard = max(fit_max_jaccard, jac)
            clean.append(t)

        assert len(clean) >= 256, (kind, len(clean))
        cursor = 0
        for topo, cnt, pattern in FIT_TOPOLOGY_COUNTS:
            for _ in range(cnt):
                t = copy.deepcopy(clean[cursor])
                cursor += 1
                fit_idx = len(fit_jobs)
                t['stage_widths'] = list(topo)
                t['generation_caps'] = _caps_for_depth(kind, len(topo))
                t['fit_index'] = fit_idx
                t['fit_pattern'] = pattern
                t['fit_record_id'] = f'fit_{fit_idx:04d}'
                pub_h = public_hash(t)
                fit_hashes.add(pub_h)
                fit_source_ids.add((t['source_domain'], t['source_id']))
                fit_topology_hist[f"{t['domain']}:{topo}"] += 1
                fit_jobs.append({
                    'fit_index': fit_idx,
                    'fit_record_id': t['fit_record_id'],
                    'kind': t['kind'],
                    'domain': t['domain'],
                    'source_domain': t['source_domain'],
                    'source_dataset': t['source_dataset'],
                    'source_split': t['source_split'],
                    'source_id': t['source_id'],
                    'task_id': t['id'],
                    'public_content_sha256': pub_h,
                    'stage_widths': list(topo),
                    'generation_caps': list(t['generation_caps']),
                    'pattern': pattern,
                    'task': {k: v for k, v in t.items() if k != '_answer'},
                })

    _dump(study / 'data/fit_pool/fit_plan.json', {
        'schema': 'stage97-public-fit-plan/v1',
        'count': len(fit_jobs),
        'topology_types': len(FIT_TOPOLOGY_COUNTS),
        'topologies': [{'widths': list(w), 'per_domain': c, 'pattern': p} for w, c, p in FIT_TOPOLOGY_COUNTS],
        'jobs': fit_jobs,
    })

    # Write strict zero-leak isolation & selection manifests
    isolation = {
        'schema': 'stage97-public-isolation/v1',
        'gate': 'PASS',
        'formal_count': sum(len(v) for v in formal_tasks.values()),
        'warmup_count': sum(len(v) for v in warmup_tasks.values()),
        'fit_count': len(fit_jobs),
        'fit_topology_cells': len(fit_topology_hist),
        'fit_distinct_topologies': len(FIT_TOPOLOGY_COUNTS),
        'checks': {
            'all_datasets_public_no_synthetic_generators': True,
            'hash_intersection_empty': len(formal_hashes & fit_hashes) == 0,
            'source_id_intersection_empty': len(formal_source_ids & fit_source_ids) == 0,
            'max_ngram_jaccard_below_0_80': fit_max_jaccard < NGRAM_JACCARD_THRESHOLD,
        },
        'max_ngram_jaccard': fit_max_jaccard,
        'selection': selection_summary,
    }
    assert all(isolation['checks'].values()), isolation
    _dump(prep_rt / 'SELECTION.json', isolation)
    _dump(prep_rt / 'DATA_ISOLATION.json', isolation)
    print(json.dumps(isolation, indent=2))


if __name__ == '__main__':
    import sys
    build(sys.argv[1])
