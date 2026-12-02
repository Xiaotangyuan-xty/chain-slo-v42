"""Freeze prompts and actual output lengths from two real A reference runs."""
import copy
import json
from pathlib import Path

from prepare_remote import KINDS, S, read, dump, sha


def key(row):
    return row['phase'], row['collection_id'], row['stage_id'], row['request_id']


def _attempt(case):
    pointer = case / 'LAST_PASS_ATTEMPT.json'
    if pointer.is_file():
        return case / 'attempts' / read(pointer)['attempt']
    return case / 'attempts/RUN_01'


def build(reference_cases=None, study_root=S):
    study = Path(study_root)
    if (study / 'REPLAY_FREEZE.json').exists():
        raise RuntimeError('Refusing to overwrite an existing replay freeze')
    if reference_cases is None:
        reference_cases = [read(study / ('REFERENCE_GPU' + str(gpu) + '.json'))['case']
                           for gpu in (0, 1)]
    if len(reference_cases) != 2:
        raise ValueError('Exactly two real reference cases are required')
    cases = [Path(value) for value in reference_cases]
    if len({read(case / 'PROTOCOL.json')['resources']['physical_gpu_index'] for case in cases}) != 2:
        raise RuntimeError('Reference cases must be on distinct physical cards')
    source = study / 'data/realtime/data/prepared'
    lookup = {}
    answers = {}
    for split in ('formal', 'warmup'):
        for domain in KINDS:
            path = source / (domain + '_' + split + '.json')
            if not path.is_file():
                continue
            for task in read(path):
                if task['id'] in lookup and task != lookup[task['id']]:
                    raise RuntimeError('Conflicting reference source task ID')
                lookup[task['id']] = task
            answer_path = source / (domain + '_' + split + '_answers.json')
            if answer_path.is_file():
                answers.update(read(answer_path))

    blocklist_path = study / 'assets/FIT_BLOCKLIST.json'
    fit_task_ids = set(read(blocklist_path).get('task_ids', [])) if blocklist_path.is_file() else set()
    if fit_task_ids & set(lookup):
        raise RuntimeError('Reference tasks overlap FIT blocklist')

    bank = {}
    provenance = {}
    planned_from_work = set()
    maximum = 0
    for case in cases:
        protocol = read(case / 'PROTOCOL.json')
        if protocol['mode'] != 'reference_generation' or protocol['experiment_method'] != 'A':
            raise RuntimeError('Only A natural reference cases may be frozen')
        if protocol['workflow_mode'] != 'realtime':
            raise RuntimeError('Reference source is not natural realtime generation')
        from audit import verify_audit
        if not verify_audit(case):
            raise RuntimeError('Reference audit/raw hashes must be fully PASS before freeze')
        output = _attempt(case)
        runtime = read(output / 'COMPARISON_SUITE_RUNTIME.json')
        if runtime['method'] != 'A' or runtime['candidate_modules_loaded']:
            raise RuntimeError('Reference runtime identity is not clean A')
        donor_path = output / 'ONLINE_DONOR_EVENTS.jsonl'
        if donor_path.is_file() and donor_path.read_text().strip():
            raise RuntimeError('Reference generation produced online donor events')
        engine = {key(row): row for row in read(output / 'common_audit_summary.json')['requests']}
        roots = read(output / 'ROOT_RESULTS.json')
        main_roots = [row for row in roots if row['phase'] == 'main']
        work = read(case / 'WORKLOAD.json')
        planned_from_work.update(job['task_id'] for job in work['main'])
        if len(main_roots) != len(work['main']) or any(row['status'] != 'COMPLETE' for row in main_roots):
            raise RuntimeError('Every reference root must be complete')
        gpu = protocol['resources']['physical_gpu_index']
        provenance[str(gpu)] = {'case': str(case), 'audit_sha256': sha(case / 'AUDIT.json'),
                                'attempt': output.name, 'roots': len(main_roots),
                                'method': 'A', 'natural_EOS': True,
                                'online_donor_events': 0, 'fit_events': 0}
        for root in main_roots:
            original = lookup[root['task_id']]
            task = copy.deepcopy(original)
            if task['id'] in bank:
                raise RuntimeError('Duplicate reference task across cases')
            stages = []
            for stage in sorted(root['stages'], key=lambda row: row['stage_id']):
                rows = []
                for request in sorted(stage['requests'], key=lambda row: row['request_id']):
                    native = engine[key(request)]
                    target = native['output_tokens']
                    if not native['finished'] or request['status'] != 'COMPLETE':
                        raise RuntimeError('Reference request lacks complete native evidence')
                    if not 1 <= target <= request['generation_cap']:
                        raise RuntimeError('Actual reference output length is outside its cap')
                    if request['prompt_tokens'] + request['generation_cap'] > 8192:
                        raise RuntimeError('Reference prompt+cap exceeds model context')
                    maximum = max(maximum, request['prompt_tokens'] + request['generation_cap'])
                    rows.append({
                        'prompt': request['prompt'], 'prompt_sha256': request['prompt_sha256'],
                        'output_tokens': target, 'actual_engine_output_tokens': target,
                        'generation_cap': request['generation_cap'],
                        'state': request.get('state', ''),
                        'source_generated_text': request['generated_text'],
                        'source_output_sha256': request['output_sha256'],
                        'parent_output_sha256': request['parent_output_sha256'],
                        'parent_mode': 'actual_outputs',
                    })
                stages.append(rows)
            if [len(stage) for stage in stages] != root['stage_widths']:
                raise RuntimeError('Frozen graph width differs from real reference graph')
            task.update(frozen_replay=True, replay_stages=stages,
                        reference_score=root.get('score'),
                        reference_source={'case': str(case), 'attempt': output.name,
                                          'collection_id': root['collection_id'],
                                          'audit_sha256': sha(case / 'AUDIT.json')})
            bank[task['id']] = task

    plan_path = study / 'REFERENCE_PLAN.json'
    expected_ids = set(read(plan_path)['task_ids']) if plan_path.is_file() else planned_from_work
    if set(bank) != expected_ids or not bank:
        raise RuntimeError('Reference cases do not cover exactly the planned task IDs')
    target = study / 'data/replay/data/prepared'
    target.mkdir(parents=True, exist_ok=False)
    counts = {}
    for split in ('formal', 'warmup'):
        total = 0
        for domain in KINDS:
            source_tasks = read(source / (domain + '_' + split + '.json'))
            selected = [bank[task['id']] for task in source_tasks if task['id'] in bank]
            dump(target / (domain + '_' + split + '.json'), selected)
            dump(target / (domain + '_' + split + '_answers.json'),
                 {task['id']: answers[task['id']] for task in selected if task['id'] in answers})
            total += len(selected)
        counts[split] = total
    if sum(counts.values()) != len(bank):
        raise RuntimeError('Replay files do not preserve every frozen reference task')
    freeze = {
        'gate': 'PASS', 'schema': 'ours1-real-reference-replay-freeze/v1',
        'reference_roots': len(bank), 'counts': counts, 'source_generation': provenance,
        'maximum_actual_prompt_plus_cap': maximum,
        'all_paired_methods_share_prompts_graphs_caps_and_actual_output_lengths': True,
        'model_still_executes_every_generated_token': True,
        'reference_generation_not_part_of_formal_window_time': True,
        'reference_EOS_was_natural_and_had_no_target': True,
        'reference_generation_excluded_from_FIT_and_online_donor': True,
        'formal_replay_uses_explicit_actual_reference_lengths': True,
        'quality_scope': 'Frozen prompts preserve real parent trajectories; replay quality is diagnostic, not natural online quality',
        'files': {str(path.relative_to(study)): sha(path)
                  for path in sorted((study / 'data/replay').rglob('*.json'))},
    }
    dump(study / 'REPLAY_FREEZE.json', freeze)
    return freeze


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
