"""Collect actual audited formal runs for stage97 without inventing receipts."""
import csv
import json
from pathlib import Path
import sys

from prepare_remote import PAIR_GROUPS, S, read, dump
from audit import observed_event_metrics, verify_audit

FIELDS = ['case', 'attempt', 'part', 'pair_group', 'pair_name', 'rate', 'method', 'runtime_method',
          'GPU', 'gpu_uuid', 'B_blocks', 'default_B', 'N', 'H', 'seed', 'workload_sha256',
          'audit_gate', 'raw_verified', 'arrived', 'completed', 'timely_completed', 'credit',
          'credit_per_second', 'timely_roots_per_second', 'window_output_tokens',
          'output_tokens_per_second', 'scheduler_thread_cpu_seconds', 'decision_events',
          'online_events', 'online_inserts', 'online_evictions', 'cold_start_events',
          'covered_events', 'covered_topologies', 'probe_starts', 'probe_finishes',
          'probe_finished_normally']


def _pair_meta(gpu, seed, rate):
    for g in PAIR_GROUPS:
        if g['gpu'] == gpu and g['seed'] == seed and float(g['rate']) == float(rate):
            return g['group'], g['name']
    return None, None


def _record(case):
    case = Path(case)
    audit_path = case / 'AUDIT.json'
    if not audit_path.is_file():
        return None
    result = read(audit_path)
    protocol = read(case / 'PROTOCOL.json')
    spec = read(case / 'CASE_SPEC.json')
    work = read(case / 'WORKLOAD.json')
    pair_group, pair_name = _pair_meta(spec['GPU'], work.get('seed'), spec['rate'])
    record = {'case': str(case), 'attempt': result['attempt'], 'part': spec['part'],
              'pair_group': pair_group, 'pair_name': pair_name,
              'rate': spec['rate'], 'method': spec['experiment_method'],
              'runtime_method': protocol['candidate_version'],
              'GPU': spec['GPU'], 'gpu_uuid': spec['gpu_uuid'], 'B_blocks': spec['B_blocks'],
              'default_B': spec['default_B'], 'N': len(work['main']), 'H': protocol['cutoff_seconds'],
              'seed': work.get('seed'), 'workload_sha256': spec['workload_sha256'],
              'audit_gate': result['gate'], 'raw_verified': verify_audit(case),
              'audit': result, 'protocol': protocol, 'case_spec': spec, **result['metrics']}
    if protocol['candidate_version'] == 'Ours1':
        observed = observed_event_metrics(case / 'attempts' / result['attempt'])
        for name, value in observed.items():
            record.setdefault(name, value)
    return record


def _csv(path, records):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in FIELDS})


def collect(study_root=S):
    study = Path(study_root)
    records = [record for case in sorted((study / 'cases').glob('*'))
               if case.is_dir() for record in [_record(case)] if record is not None]
    main = [record for record in records if record['part'] == 'main']
    dump(study / 'COLLECTED_MAIN.json', main)
    _csv(study / 'COLLECTED_MAIN.csv', main)
    return {'main': main}


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else S
    print(json.dumps({name: len(value) for name, value in collect(root).items()}, indent=2))
