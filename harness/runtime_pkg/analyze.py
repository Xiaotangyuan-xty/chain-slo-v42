"""Dual-GPU paired analysis with independent technical and performance gates for stage97."""
import csv
import json
from pathlib import Path
import sys

from prepare_remote import PAIR_GROUPS, S, dump
from collect import collect

PAIR_FIELDS = ['pair_group', 'pair_name', 'rate', 'N', 'seed', 'GPU', 'B_blocks', 'workload_sha256',
               'same_cell', 'technical_gate', 'A_credit_per_second', 'Ours1_credit_per_second',
               'credit_delta_per_second', 'credit_ratio', 'A_timely_completed', 'Ours1_timely_completed',
               'A_output_tokens_per_second', 'Ours1_output_tokens_per_second', 'Ours1_strictly_greater']


def evaluate_performance_gate(pairs):
    expected_groups = {g['group'] for g in PAIR_GROUPS}
    if {row.get('pair_group') for row in pairs} != expected_groups:
        return False
    for row in pairs:
        a = row.get('A_credit_per_second')
        c = row.get('Ours1_credit_per_second')
        if not isinstance(a, (int, float)) or not isinstance(c, (int, float)):
            return False
        if not c > a:
            return False
    return True


def _pair(group_spec, rows):
    gid = group_spec['group']
    gname = group_spec['name']
    methods = {row['method']: row for row in rows}
    if set(methods) != {'A', 'Ours1'} or len(rows) != 2:
        return {'pair_group': gid, 'pair_name': gname, 'rate': group_spec['rate'],
                'GPU': group_spec['gpu'], 'seed': group_spec['seed'],
                'same_cell': False, 'technical_gate': 'FAIL',
                'Ours1_strictly_greater': False, 'methods': methods}
    baseline, candidate = methods['A'], methods['Ours1']
    identity_fields = ('GPU', 'gpu_uuid', 'B_blocks', 'default_B', 'N', 'H', 'seed', 'workload_sha256')
    same = (all(baseline[field] == candidate[field] for field in identity_fields)
            and baseline['GPU'] == group_spec['gpu']
            and baseline['seed'] == group_spec['seed']
            and baseline['N'] == group_spec['N']
            and float(baseline['H']) == float(group_spec['H'])
            and float(baseline['rate']) == float(group_spec['rate']))
    technical = (same and baseline['audit_gate'] == candidate['audit_gate'] == 'PASS'
                 and baseline.get('raw_verified') is True and candidate.get('raw_verified') is True)
    a_credit = baseline['credit_per_second']
    c_credit = candidate['credit_per_second']
    return {
        'pair_group': gid, 'pair_name': gname, 'rate': baseline['rate'],
        'N': baseline['N'], 'seed': baseline['seed'], 'GPU': baseline['GPU'],
        'B_blocks': baseline['B_blocks'], 'workload_sha256': baseline['workload_sha256'],
        'same_cell': same, 'technical_gate': 'PASS' if technical else 'FAIL',
        'A_credit_per_second': a_credit, 'Ours1_credit_per_second': c_credit,
        'credit_delta_per_second': c_credit - a_credit,
        'credit_ratio': c_credit / a_credit if a_credit else None,
        'A_timely_completed': baseline.get('timely_completed'),
        'Ours1_timely_completed': candidate.get('timely_completed'),
        'A_output_tokens_per_second': baseline.get('output_tokens_per_second'),
        'Ours1_output_tokens_per_second': candidate.get('output_tokens_per_second'),
        'Ours1_strictly_greater': c_credit > a_credit,
        'A': baseline, 'Ours1': candidate,
    }


def analyze(study_root=S):
    study = Path(study_root)
    collected = collect(study)
    by_group = {}
    for row in collected['main']:
        by_group.setdefault((row['GPU'], row.get('seed'), float(row['rate'])), []).append(row)
    pairs = []
    for group_spec in PAIR_GROUPS:
        rows = by_group.get((group_spec['gpu'], group_spec['seed'], float(group_spec['rate'])), [])
        pairs.append(_pair(group_spec, rows))
    technical = len(pairs) == len(PAIR_GROUPS) and all(row['technical_gate'] == 'PASS' for row in pairs)
    performance = evaluate_performance_gate(pairs)
    valid_credits = all(isinstance(row.get('A_credit_per_second'), (int, float))
                        and isinstance(row.get('Ours1_credit_per_second'), (int, float))
                        for row in pairs)
    summary = {}
    if pairs and valid_credits:
        mean_a = sum(row['A_credit_per_second'] for row in pairs) / len(pairs)
        mean_c = sum(row['Ours1_credit_per_second'] for row in pairs) / len(pairs)
        summary = {
            'mean_A_credit_per_second': mean_a,
            'mean_Ours1_credit_per_second': mean_c,
            'mean_credit_delta_per_second': mean_c - mean_a,
            'mean_credit_ratio': mean_c / mean_a if mean_a else None,
            'total_A_timely_completed': sum(row['A_timely_completed'] for row in pairs),
            'total_Ours1_timely_completed': sum(row['Ours1_timely_completed'] for row in pairs),
            'mean_A_output_tokens_per_second': sum(row['A_output_tokens_per_second'] for row in pairs) / len(pairs),
            'mean_Ours1_output_tokens_per_second': sum(row['Ours1_output_tokens_per_second'] for row in pairs) / len(pairs),
        }
    result = {
        'schema': 'stage101-anew-vs-ours-clean-audited-4rate-results/v1',
        'pairs': pairs,
        'summary': summary,
        'technical_gate': 'PASS' if technical else 'FAIL',
        'performance_gate': 'PASS' if performance else 'FAIL',
        'performance_rule': 'Ours1 credit/s must be strictly greater than A across all 4 paired rates (0.2, 0.4, 0.6, 0.8)',
        'technical_audit_independent_of_performance': True,
        'ablation_automatically_armed': False,
    }
    dump(study / 'MAIN_RESULTS.json', result)
    dump(study / 'MAIN_PAIRS.json', pairs)
    with (study / 'MAIN_PAIRS.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS, extrasaction='ignore')
        writer.writeheader()
        for row in pairs:
            writer.writerow({field: row.get(field) for field in PAIR_FIELDS})
    dump(study / 'MAIN_PERFORMANCE_GATE.json', {
        'gate': 'PASS' if performance else 'FAIL',
        'groups': [g['group'] for g in PAIR_GROUPS],
        'both_groups_Ours1_credit_strictly_greater': performance,
        'technical_gate_not_used_to_rewrite_performance': True,
    })
    dump(study / 'MAIN_TECHNICAL_GATE.json', {
        'gate': 'PASS' if technical else 'FAIL',
        'performance_not_a_technical_failure': True,
    })
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else S
    print(json.dumps(analyze(root), indent=2))
