"""Run exactly one explicitly armed phase on the GPU0/GPU1 serial queues for stage97."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from prepare_remote import S, read, dump, sha
from process_identity import identity, bind_spawn
from controller import utc
from audit import verify_audit

PHASES = ('capacity', 'reference', 'smoke', 'formal', 'ablation')


def _qualification(study):
    receipt = read(study / 'CPU_QUALIFICATION.json')
    if receipt.get('gate') != 'PASS':
        raise RuntimeError('Remote pure-CPU qualification is not PASS')
    if any(sha(study / name) != digest for name, digest in receipt['sources'].items()):
        raise RuntimeError('Runtime source changed after CPU qualification')
    return receipt


def _workers(study, phase):
    queue_path = study / (phase + '_QUEUE.json')
    arm = read(study / (phase + '_ARMED.json'))
    if arm.get('authorized') is not True or arm.get('queue_sha256') != sha(queue_path):
        raise RuntimeError('Explicit arm does not match the existing phase queue')
    queue = read(queue_path)
    children = {}
    logs = []
    for gpu in (0, 1):
        if not queue[str(gpu)]:
            continue
        log_path = study / (phase + '_gpu' + str(gpu) + '.log')
        log = log_path.open('a')
        logs.append(log)
        command = [sys.executable, str(study / 'worker.py'), str(gpu), phase, str(study)]
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
               'PYTHONPATH': str(study) + os.pathsep + os.environ.get('PYTHONPATH', '')}
        proc = subprocess.Popen(command, cwd=study, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        children[gpu] = proc
        dump(study / (phase + '_gpu' + str(gpu) + '_LAUNCH_' + str(proc.pid) + '.json'), {
            'identity': bind_spawn(proc, command, ''), 'GPU': gpu, 'phase': phase, 'utc': utc()})
    while any(proc.poll() is None for proc in children.values()):
        dump(study / (phase + '_PROGRESS.json'), {
            'phase': phase, 'utc': utc(),
            'returncodes': {str(gpu): proc.poll() for gpu, proc in children.items()},
            'accepted_audits': sum(read(case / 'AUDIT.json').get('gate') == 'PASS'
                                   for case in (study / 'cases').glob('*')
                                   if (case / 'AUDIT.json').is_file()),
        })
        time.sleep(5)
    for log in logs:
        log.close()
    failed = {gpu: proc.returncode for gpu, proc in children.items() if proc.returncode != 0}
    if failed:
        raise RuntimeError('Worker failed; raw attempts preserved and no next phase started: ' + str(failed))
    return queue


def _finish(study, phase, queue):
    if phase == 'capacity':
        capacities = {str(gpu): read(study / 'capacity' / ('gpu' + str(gpu)) / 'CAPACITY.json')
                      for gpu in (0, 1)}
        if any(row['gate'] != 'PASS' or not row['native_vllm'] or row['requests_sent'] != 0
               or not row['B_blocks'] for row in capacities.values()):
            raise RuntimeError('Capacity evidence incomplete')
        dump(study / 'CAPACITIES.json', {'gate': 'PASS', 'cards': capacities,
                                         'actual_ENGINE_READY_B': True, 'requests_sent': 0})
    elif phase == 'reference':
        for gpu in (0, 1):
            if read(study / ('REFERENCE_GPU' + str(gpu) + '.json'))['gate'] != 'PASS':
                raise RuntimeError('Reference evidence incomplete')
        from replay_bank import build
        build(study_root=study)
    elif phase == 'smoke':
        cases = [Path(row['case']) for rows in queue.values() for row in rows]
        if not cases or any(not verify_audit(case) for case in cases):
            raise RuntimeError('Smoke technical audit failed')
        dump(study / 'SMOKE_GATE.json', {'gate': 'PASS', 'technical_only': True,
                                         'cases': [str(case) for case in cases]})
    elif phase == 'formal':
        from analyze import analyze
        analyze(study)
    elif phase == 'ablation':
        cases = [Path(row['case']) for rows in queue.values() for row in rows]
        if not cases or any(not verify_audit(case) for case in cases):
            raise RuntimeError('Ablation technical audit failed')
        rows = []
        for case in cases:
            aud = read(case / 'AUDIT.json')
            spec = read(case / 'CASE_SPEC.json')
            m = aud['metrics']
            rows.append({
                'name': spec['name'], 'GPU': spec['GPU'], 'B_blocks': spec['B_blocks'],
                'rate': spec['rate'], 'gate': aud['gate'],
                'credit_per_second': m['credit_per_second'],
                'timely_completed': m['timely_completed'],
                'completed': m['completed'],
                'output_tokens_per_second': m['output_tokens_per_second'],
                'scheduler_thread_cpu_seconds': m['scheduler_thread_cpu_seconds'],
                'scheduler_cpu_P95_ms': m['scheduler_cpu_P95_ms'],
            })
        dump(study / 'ABLATION_RESULTS.json', {'gate': 'PASS', 'cases': rows})


def run_phase(phase, study_root=S):
    if phase not in PHASES:
        raise ValueError('Unknown phase')
    study = Path(study_root)
    _qualification(study)
    dump(study / ('DRIVER_' + phase + '_STARTED_' + str(os.getpid()) + '.json'), {
        'identity': identity(os.getpid()), 'phase': phase, 'utc': utc(),
        'single_explicit_phase': phase, 'automatic_next_phase': False})
    try:
        queue = _workers(study, phase)
        _finish(study, phase, queue)
        dump(study / (phase + '_STATUS.json'), {
            'phase': phase, 'state': 'COMPLETE', 'utc': utc(),
            'next_phase_automatically_started': False,
            'ablation_automatically_armed': False})
    except BaseException as error:
        dump(study / (phase + '_STATUS.json'), {
            'phase': phase, 'state': 'FAILED_PRESERVED', 'utc': utc(),
            'error': repr(error), 'traceback': traceback.format_exc(),
            'next_phase_automatically_started': False})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True, choices=PHASES)
    parser.add_argument('--study', default=str(S))
    args = parser.parse_args()
    run_phase(args.phase, Path(args.study))


if __name__ == '__main__':
    main()
