"""Start an existing armed plan for stage97; never prepare, arm, or advance a phase."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from prepare_remote import R, S, read, dump, sha
from process_identity import bind_spawn
from controller import utc
from driver import PHASES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=PHASES)
    parser.add_argument('--study', default=str(S))
    args = parser.parse_args()
    study = Path(args.study)
    queue = study / (args.phase + '_QUEUE.json')
    arm = read(study / (args.phase + '_ARMED.json'))
    if arm.get('authorized') is not True or arm.get('queue_sha256') != sha(queue):
        raise RuntimeError('An existing explicit arm matching the queue is required')
    qualification = read(study / 'CPU_QUALIFICATION.json')
    if qualification['gate'] != 'PASS' or any(sha(study / name) != digest
            for name, digest in qualification['sources'].items()):
        raise RuntimeError('CPU qualification is missing, failed, or stale')
    prep_path = study / 'PREPARE.json'
    python = read(prep_path if prep_path.is_file() else (R / 'PREPARE.json'))['python']
    command = [python, str(study / 'driver.py'), '--phase', args.phase, '--study', str(study)]
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
           'PYTHONPATH': str(study) + os.pathsep + os.environ.get('PYTHONPATH', '')}
    log = (study / ('DRIVER_' + args.phase + '.log')).open('a')
    proc = subprocess.Popen(command, cwd=study, env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {'identity': bind_spawn(proc, command, ''), 'root': str(study),
               'phase': args.phase, 'state': 'DRIVER_STARTED', 'utc': utc(),
               'existing_plan_only': True, 'armed_by_this_script': False,
               'next_phase_automatically_started': False}
    dump(study / ('LAUNCH_' + args.phase + '_' + str(proc.pid) + '.json'), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
