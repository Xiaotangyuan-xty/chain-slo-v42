"""Serial per-card queue with PASS reuse and immutable failed attempts for stage97."""
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback

from prepare_remote import S, read, dump, sha
from controller import execute, utc
from audit import audit, verify_audit
from process_identity import identity


def reusable(case, phase):
    case = Path(case)
    spec = read(case / 'CASE_SPEC.json')
    if sha(case / 'PROTOCOL.json') != spec['protocol_sha256'] \
            or sha(case / 'WORKLOAD.json') != spec['workload_sha256']:
        raise RuntimeError('Frozen case inputs changed; PASS reuse refused')
    if phase == 'capacity':
        path = case / 'CAPACITY.json'
        if not path.is_file():
            return False
        result = read(path)
        output = case / 'attempts' / result.get('attempt', '')
        controller_path = output / 'CONTROLLER_RECEIPT.json'
        engine_path = output / 'ENGINE_READY.json'
        if not controller_path.is_file() or not engine_path.is_file():
            return False
        controller = read(controller_path)
        return (result.get('gate') == 'PASS' and result.get('native_vllm') is True
                and result.get('requests_sent') == 0 and result.get('B_blocks', 0) > 0
                and result.get('num_gpu_blocks_override') is None
                and controller.get('gate') == 'PASS' and controller.get('gpu_released') is True
                and sha(controller_path) == result.get('controller_receipt_sha256')
                and sha(engine_path) == result.get('engine_ready_sha256')
                and read(engine_path)['resources']['gpu_blocks'] == result['B_blocks'])
    return (case / 'AUDIT.json').is_file() and verify_audit(case)


def main(gpu, phase, study_root=S):
    gpu = int(gpu)
    if gpu not in (0, 1):
        raise ValueError('Only GPU0 and GPU1 workers are authorized')
    study = Path(study_root)
    status_path = study / (phase + '_gpu' + str(gpu) + '_STATUS.json')
    completed = []

    def report(state, **fields):
        dump(status_path, {'state': state, 'GPU': gpu, 'phase': phase, 'utc': utc(),
                           'completed': completed, **fields})

    with open('/tmp/xuetianyou_ours1_a40_gpu' + str(gpu) + '.lock', 'a+') as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                report('WAITING_GPU_QUEUE_LOCK', other_processes_untouched=True)
                if (study / 'HOLD.json').exists():
                    raise RuntimeError('HOLD while waiting for queue lock')
                time.sleep(5)
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + ' ' + str(study))
        lock.flush()
        try:
            for spec in read(study / (phase + '_QUEUE.json'))[str(gpu)]:
                if (study / 'HOLD.json').exists():
                    raise RuntimeError('HOLD: no new case started')
                case = Path(spec['case'])
                if reusable(case, phase):
                    report('REUSED_PASS', case=str(case), identity=identity(os.getpid()),
                           raw_hashes_reverified=True)
                    if phase == 'reference':
                        result = read(case / 'AUDIT.json')
                        dump(study / ('REFERENCE_GPU' + str(gpu) + '.json'), {
                            'gate': 'PASS', 'case': str(case), 'attempt': result['attempt'],
                            'audit_sha256': sha(case / 'AUDIT.json'), 'method': 'A',
                            'natural_reference': True, 'online_donor_source': False,
                        })
                    completed.append({'case': str(case), 'reused': True})
                    continue
                report('RUNNING', case=str(case), identity=identity(os.getpid()))
                execute(case)
                if phase != 'capacity':
                    result = audit(case)
                    dump(case / 'LAST_PASS_ATTEMPT.json', {
                        'attempt': result['attempt'], 'audit_sha256': sha(case / 'AUDIT.json'),
                        'technical_gate': 'PASS',
                    })
                    if phase == 'reference':
                        dump(study / ('REFERENCE_GPU' + str(gpu) + '.json'), {
                            'gate': 'PASS', 'case': str(case), 'attempt': result['attempt'],
                            'audit_sha256': sha(case / 'AUDIT.json'), 'method': 'A',
                            'natural_reference': True, 'online_donor_source': False,
                        })
                completed.append({'case': str(case), 'reused': False})
            report('COMPLETE')
        except BaseException as error:
            report('FAILED_PRESERVED', error=repr(error), traceback=traceback.format_exc(),
                   failed_attempts_never_overwritten=True, healthy_other_card_untouched=True)
            raise


if __name__ == '__main__':
    main(*sys.argv[1:])
