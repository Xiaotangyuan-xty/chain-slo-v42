"""CPU-only explicit plan construction for stage97 (Anew vs ours_fixed paired study)."""
import argparse
from pathlib import Path

from prepare_remote import (KINDS, PAIR_GROUPS, S, UUIDS, make_case, write_queue,
                            read, dump, sha)
from mixture import make_work, paired_workloads, widths


def initialize(study_root=S):
    study = Path(study_root)
    authorization = study / 'AUTHORIZATION.json'
    expected = {'allowed_physical_gpus': [0, 1],
                'gpu_uuids': {str(gpu): uuid for gpu, uuid in UUIDS.items()},
                'coexistence_allowed': False, 'external_processes_may_be_signaled': False}
    if authorization.is_file():
        if read(authorization) != expected:
            raise RuntimeError('Existing AUTHORIZATION.json differs from this study')
    else:
        dump(authorization, expected)
    runtime = Path(__file__).resolve().parent
    dump(study / 'RUNTIME_SOURCE_HASHES.json', {
        path.name: sha(path) for path in sorted(runtime.glob('*.py'))})
    return authorization


def _public(study, dataset, split):
    result = []
    for kind in KINDS:
        path = study / 'data' / dataset / 'data/prepared' / (kind + '_' + split + '.json')
        tasks = read(path)
        if split == 'formal' and len(tasks) != 128:
            raise RuntimeError('Each formal class must contain exactly 128 formal tasks: ' + kind)
        result.extend(tasks)
    return result


def _check_disjoint(formal, warmup, study=None):
    formal_ids = {task['id'] for task in formal}
    warm_ids = {task['id'] for task in warmup}
    if not warmup or (formal_ids & warm_ids):
        raise RuntimeError('Warmup must be nonempty and disjoint from formal tasks')
    if study is not None:
        blocklist_path = Path(study) / 'assets/FIT_BLOCKLIST.json'
        if blocklist_path.is_file():
            fit_ids = set(read(blocklist_path).get('task_ids', []))
            if (formal_ids | warm_ids) & fit_ids:
                raise RuntimeError('Formal/warmup tasks overlap FIT blocklist')


def _job(task, cid):
    multiplier = cid % 4 + 1
    return {'kind': task['kind'], 'domain': task['domain'],
            'source_domain': task.get('source_domain', task['domain']),
            'task_id': task['id'], 'collection_id': cid, 'arrival_offset_seconds': 0.,
            'stage_widths': list(widths(task)),
            'received_slo': [2. * multiplier, .1 * multiplier, 20. * multiplier]}


def plan_capacity(study_root=S):
    study = Path(study_root)
    initialize(study)
    queue = {'0': [], '1': []}
    for gpu in (0, 1):
        case = make_case('gpu' + str(gpu), gpu, 'native_vllm', 'capacity',
                         {'main': [], 'warmup': []}, study_root=study)
        queue[str(gpu)].append({'case': str(case)})
    return write_queue('capacity', queue, study)


def plan_reference(study_root=S):
    study = Path(study_root)
    capacities = {gpu: read(study / 'capacity' / ('gpu' + str(gpu)) / 'CAPACITY.json')
                  for gpu in (0, 1)}
    if any(row['gate'] != 'PASS' or row['requests_sent'] != 0 for row in capacities.values()):
        raise RuntimeError('Reference planning requires actual PASS capacities')
    formal = _public(study, 'realtime', 'formal')
    warmup = _public(study, 'realtime', 'warmup')
    _check_disjoint(formal, warmup, study=study)
    tasks = formal + warmup
    queues = {'0': [], '1': []}
    work = {'0': {'schema': 'natural-reference/v1', 'main': [], 'warmup': [], 'H': 21600.},
            '1': {'schema': 'natural-reference/v1', 'main': [], 'warmup': [], 'H': 21600.}}
    for index, task in enumerate(sorted(tasks, key=lambda row: (row['kind'], row['id']))):
        gpu = index % 2
        work[str(gpu)]['main'].append(_job(task, index))
    for gpu in (0, 1):
        dump(study / ('REFERENCE_WORK_GPU' + str(gpu) + '.json'), work[str(gpu)])
        case = make_case('gpu' + str(gpu), gpu, 'A', 'reference_generation', work[str(gpu)],
                         default_B=capacities[gpu]['B_blocks'], part='reference_only',
                         dataset='realtime', study_root=study, reference_concurrency=16)
        queues[str(gpu)].append({'case': str(case)})
    dump(study / 'REFERENCE_PLAN.json', {
        'task_ids': [task['id'] for task in tasks], 'formal_per_class': 128,
        'formal_tasks': len(formal), 'independent_warmup_tasks': len(warmup),
        'reference_method': 'A', 'natural_EOS': True, 'bounded_concurrency': 16,
        'all_reference_tasks_must_complete': True,
    })
    return write_queue('reference', queues, study)


def _replay_public(study):
    formal = _public(study, 'replay', 'formal')
    warmup = _public(study, 'replay', 'warmup')
    _check_disjoint(formal, warmup, study=study)
    return formal, warmup


def plan_smoke(study_root=S):
    study = Path(study_root)
    if read(study / 'REPLAY_FREEZE.json')['gate'] != 'PASS':
        raise RuntimeError('Smoke planning requires a real replay freeze')
    public, warmup = _replay_public(study)
    work = make_work(public, rate=.2, seed=2026120140, H=300, N=32, warmup_public=warmup)
    gpu = 0
    default_b = read(study / 'capacity/gpu0/CAPACITY.json')['B_blocks']
    queue = {'0': [], '1': []}
    for index, method in enumerate(('Ours1',)):
        case = make_case('smoke_' + method, gpu, method, 'smoke', work,
                         default_B=default_b, rate=.2, part='smoke', dataset='replay',
                         index=index, study_root=study)
        queue['0'].append({'case': str(case)})
    dump(study / 'SMOKE_PLAN.json', {'H': 300, 'N': 32, 'rate': 0.2, 'paired': False,
                                    'workload_sha256': sha(study / 'smoke/smoke_Ours1/WORKLOAD.json')})
    return write_queue('smoke', queue, study)


def plan_formal(study_root=S):
    study = Path(study_root)
    if read(study / 'REPLAY_FREEZE.json')['gate'] != 'PASS':
        raise RuntimeError('Formal planning requires a real replay freeze')
    public, warmup = _replay_public(study)
    queue = {'0': [], '1': []}
    plan = []
    for group_spec in PAIR_GROUPS:
        gid = group_spec['group']
        gpu = group_spec['gpu']
        rate = group_spec['rate']
        n = group_spec['N']
        h = group_spec['H']
        seed = group_spec['seed']
        first, second = paired_workloads(public, warmup, rate=rate, seed=seed, H=h, N=n)
        default_b = read(study / 'capacity' / ('gpu' + str(gpu)) / 'CAPACITY.json')['B_blocks']
        rate_name = str(rate).replace('.', 'p')
        dump(study / 'proposed' / ('g' + str(gid) + '_r' + rate_name + '.json'), first)
        pair = []
        for method, work in zip(('A', 'Ours1'), (first, second)):
            name = 'r' + rate_name + '_g' + str(gid) + '_' + method
            case = make_case(name, gpu, method, 'formal', work, default_B=default_b,
                             rate=rate, part='main', dataset='replay', index=len(plan),
                             study_root=study)
            spec = read(case / 'CASE_SPEC.json')
            spec.update(case=str(case), N=len(work['main']), H=h, seed=seed,
                        pair_group=gid, pair_name=group_spec['name'])
            pair.append(spec)
            queue[str(gpu)].append(spec)
        if (pair[0]['workload_sha256'] != pair[1]['workload_sha256']
                or pair[0]['B_blocks'] != pair[1]['B_blocks']
                or pair[0]['GPU'] != pair[1]['GPU']):
            raise RuntimeError('Paired formal case identity diverged')
        plan.extend(pair)
    dump(study / 'FORMAL_PLAN.json', {
        'cases': plan,
        'pair_groups': list(PAIR_GROUPS),
        'rates': sorted({g['rate'] for g in PAIR_GROUPS}),
        'H': 1800.,
        'paired_same_card_B_and_workload': True,
        'formal_armed': False,
    })
    return write_queue('formal', queue, study)


ABLATION_SPECS = (
    # GPU1 (same physical card as r0p4_g2_Ours1): full-KV B=12495 active component ablations
    {'name': 'abl_no_workset_filter', 'gpu': 1, 'fraction': 1, 'anchor': 'r0p4_g2_Ours1',
     'config': {'variant': 'abl_no_workset_filter', 'enable_workset_filter': False}},
    {'name': 'abl_no_underfull_arrival', 'gpu': 1, 'fraction': 1, 'anchor': 'r0p4_g2_Ours1',
     'config': {'variant': 'abl_no_underfull_arrival', 'enable_underfull_arrival_replan': False}},
    {'name': 'abl_root_only_arrival', 'gpu': 1, 'fraction': 1, 'anchor': 'r0p4_g2_Ours1',
     'config': {'variant': 'abl_root_only_arrival', 'underfull_arrival_include_successors': False}},
    {'name': 'abl_no_periodic_replan', 'gpu': 1, 'fraction': 1, 'anchor': 'r0p4_g2_Ours1',
     'config': {'variant': 'abl_no_periodic_replan', 'enable_periodic_replan': False}},
    {'name': 'abl_no_empty_replan', 'gpu': 1, 'fraction': 1, 'anchor': 'r0p4_g2_Ours1',
     'config': {'variant': 'abl_no_empty_replan', 'enable_empty_replan': False}},
    {'name': 'abl_no_residency_protection', 'gpu': 1, 'fraction': 1, 'anchor': 'r0p4_g2_Ours1',
     'config': {'variant': 'abl_no_residency_protection', 'enable_residency_protection': False}},
    {'name': 'abl_no_swap_leak_fix', 'gpu': 1, 'fraction': 1, 'anchor': 'r0p4_g2_Ours1',
     'config': {'variant': 'abl_no_swap_leak_fix', 'enable_swap_leak_fix': False}},
    # GPU0: same-card full-KV B anchor + no_kv/no_cohort + tight-KV 0.2B triple + domain fallback
    {'name': 'abl_gpu0_clean_B', 'gpu': 0, 'fraction': 1, 'anchor': 'abl_gpu0_clean_B',
     'config': {'variant': 'abl_gpu0_clean_B'}},
    {'name': 'abl_no_kv_B', 'gpu': 0, 'fraction': 1, 'anchor': 'abl_gpu0_clean_B',
     'config': {'variant': 'abl_no_kv_B', 'enable_kv_budget': False}},
    {'name': 'abl_no_cohort_B', 'gpu': 0, 'fraction': 1, 'anchor': 'abl_gpu0_clean_B',
     'config': {'variant': 'abl_no_cohort_B', 'enable_cohort_admission': False}},
    {'name': 'abl_0p2B_clean', 'gpu': 0, 'fraction': '0.2', 'anchor': 'abl_0p2B_clean',
     'config': {'variant': 'abl_0p2B_clean'}},
    {'name': 'abl_0p2B_no_kv', 'gpu': 0, 'fraction': '0.2', 'anchor': 'abl_0p2B_clean',
     'config': {'variant': 'abl_0p2B_no_kv', 'enable_kv_budget': False}},
    {'name': 'abl_0p2B_no_cohort', 'gpu': 0, 'fraction': '0.2', 'anchor': 'abl_0p2B_clean',
     'config': {'variant': 'abl_0p2B_no_cohort', 'enable_cohort_admission': False}},
    {'name': 'abl_domain_fallback_only', 'gpu': 0, 'fraction': 1, 'anchor': 'abl_gpu0_clean_B',
     'config': {'variant': 'abl_domain_fallback_only',
                'masked_widths': [[1, 3, 1, 1], [3, 2, 1, 1]]}},
)


def plan_ablation(study_root=S):
    study = Path(study_root)
    if read(study / 'REPLAY_FREEZE.json')['gate'] != 'PASS':
        raise RuntimeError('Ablation planning requires a real replay freeze')
    public, warmup = _replay_public(study)
    work, _ = paired_workloads(public, warmup, rate=0.4, seed=2026120114, H=1800.0, N=720)
    queue = {'0': [], '1': []}
    plan = []
    for idx, item in enumerate(ABLATION_SPECS):
        gpu = item['gpu']
        default_b = read(study / 'capacity' / ('gpu' + str(gpu)) / 'CAPACITY.json')['B_blocks']
        case = make_case(
            item['name'], gpu, 'Ours1', 'ablation', work,
            default_B=default_b, fraction=item['fraction'], rate=0.4,
            part='ablation', dataset='replay', index=idx, study_root=study,
            ours1_config=item['config'],
        )
        spec = read(case / 'CASE_SPEC.json')
        spec.update(case=str(case), N=len(work['main']), H=1800.0, seed=2026120114,
                    anchor=item['anchor'], fraction=str(item['fraction']),
                    ours1_config=item['config'])
        plan.append(spec)
        queue[str(gpu)].append(spec)
    dump(study / 'ABLATION_PLAN.json', {
        'cases': plan, 'rate': 0.4, 'N': 720, 'H': 1800.0, 'seed': 2026120114,
        'ablation_armed': False,
    })
    return write_queue('ablation', queue, study)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('initialize', 'capacity', 'reference', 'smoke', 'formal', 'ablation'))
    parser.add_argument('--study', default=str(S))
    args = parser.parse_args()
    actions = {'initialize': initialize, 'capacity': plan_capacity,
               'reference': plan_reference, 'smoke': plan_smoke,
               'formal': plan_formal, 'ablation': plan_ablation}
    print(actions[args.action](Path(args.study)))


if __name__ == '__main__':
    main()
