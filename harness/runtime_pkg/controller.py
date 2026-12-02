"""One strictly owned server/client process set per case attempt for stage97 (Anew)."""
import csv
import datetime
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

from runtime_limits import configure_descriptors
from port_guard import wait_for_ports
from loading_control import SerializedStartup, StartupBudget, monitor_loading
from process_identity import bind_spawn
from owned_cleanup import stop_registered_child
from prepare_remote import R, S, UUIDS, read, dump, sha


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def gpu_state(gpu):
    if gpu not in UUIDS:
        raise ValueError('Only GPU0 and GPU1 may be queried for this study')

    def query(args):
        return subprocess.check_output(['nvidia-smi', '-i', str(gpu), *args],
                                       text=True, timeout=10).strip()

    info = query(['--query-gpu=index,uuid,memory.used,utilization.gpu,memory.free',
                  '--format=csv,noheader,nounits'])
    fields = next(csv.reader(io.StringIO(info)))
    if len(fields) != 5:
        raise RuntimeError('Unexpected nvidia-smi GPU row')
    apps_raw = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
         '--format=csv,noheader,nounits'], text=True, timeout=10)
    uuid = fields[1].strip()
    apps = [{'gpu_uuid': row[0].strip(), 'pid': int(row[1].strip()),
             'memory_MiB': row[2].strip()}
            for row in csv.reader(io.StringIO(apps_raw))
            if len(row) >= 3 and row[0].strip() == uuid and row[1].strip().isdigit()]
    return {'physical_gpu_index': int(fields[0]), 'gpu_uuid': uuid,
            'memory_used_MiB': int(fields[2]), 'utilization_gpu_percent': int(fields[3]),
            'memory_free_MiB': int(fields[4]), 'process_rows': apps, 'raw': info}


def gpu_idle(state, gpu, uuid=None):
    expected = uuid or UUIDS[gpu]
    return (gpu in UUIDS and state.get('physical_gpu_index') == gpu
            and state.get('gpu_uuid') == expected
            and state.get('memory_used_MiB') == 0
            and state.get('utilization_gpu_percent') == 0
            and state.get('process_rows') == [])


def require_gpu_idle(gpu, uuid=None):
    state = gpu_state(gpu)
    if not gpu_idle(state, gpu, uuid):
        raise RuntimeError('Assigned GPU is not exclusively idle; no process was signaled: '
                           + json.dumps(state, sort_keys=True))
    return state


def server_arguments(protocol, profile, python, case, output):
    method = protocol['candidate_version']
    native = method == 'native_vllm'
    arm = protocol['runtime_arm']
    args = [str(python), str(Path(case) / 'programs/window_server.py'), str(R), str(case), str(output),
            '--host', '127.0.0.1', '--port', str(protocol['http_ports'][arm]),
            '--prediction-port', str(protocol['prediction_ports'][arm]),
            '--model', profile['model_path'],
            '--prediction-model-path', profile['qrf_model'],
            '--prediction-tokenizer-path', profile['qrf_vectorizer'],
            '--scheduling-policy', 'fcfs' if native else 'jitserve',
            '--graph-structure-type', 'tot',
            '--graph-matching-mode', 'none' if native else 'online',
            '--stage-ratio-method', 'execution_time',
            '--enable-chunked-prefill', 'True', '--disable-async-output-proc',
            '--enforce-eager', '--penalty-factor', '100', '--dtype', 'bfloat16',
            '--max-model-len', '8192', '--seed', '0', '--max-num-seqs', '32',
            '--max-num-batched-tokens', '2048', '--swap-space', '1',
            '--gpu-memory-utilization', '0.90', '--tensor-parallel-size', '1',
            '--block-size', '16', '--top-k-selection', '3',
            '--search-strategy', 'sliding_window', '--max-swaps-per-iter', '3',
            '--gmax-window', '32', '--refine-interval', '50', '--refine-mode', 'conditional']
    override = protocol['resources']['num_gpu_blocks_override']
    if protocol['mode'] == 'capacity':
        if override is not None:
            raise RuntimeError('Capacity must discover native blocks without an override')
    elif override is not None:
        args += ['--num-gpu-blocks-override', str(override)]
    else:
        raise RuntimeError('Non-capacity case is missing its measured block binding')
    if native:
        args += ['--disable-prediction', '--disable-graph-matching']
    return args


def _next_attempt(case):
    numbers = [int(path.name.split('_')[1]) for path in (case / 'attempts').glob('RUN_*')
               if path.name.split('_')[1].isdigit()]
    output = case / 'attempts' / ('RUN_' + str(max(numbers, default=0) + 1).zfill(2))
    output.mkdir(exist_ok=False)
    return output


def _verify_assets(protocol):
    if not protocol.get('asset_receipt'):
        raise RuntimeError('Case has no bound asset verification receipt')
    receipt_path = Path(protocol['asset_receipt'])
    if sha(receipt_path) != protocol['asset_receipt_sha256']:
        raise RuntimeError('Asset receipt changed after case freeze')
    assets = read(receipt_path)
    if assets['gate'] != 'PASS':
        raise RuntimeError('Asset verification gate is not PASS')
    for name, spec in assets['files'].items():
        stat = Path(name).stat()
        if {key: getattr(stat, key) for key in spec['stat']} != spec['stat']:
            raise RuntimeError('Asset identity changed after full verification: ' + name)
    return {'gate': 'PASS', 'files': len(assets['files']),
            'receipt_sha256': protocol['asset_receipt_sha256'],
            'identity_rechecked_before_GPU': True}


def execute(case_path):
    case = Path(case_path)
    protocol = read(case / 'PROTOCOL.json')
    gpu = protocol['resources']['physical_gpu_index']
    arm = protocol['runtime_arm']
    mode = protocol['mode']
    if gpu not in UUIDS:
        raise ValueError('Unauthorized case GPU')
    output = _next_attempt(case)
    registry = []
    children = {}
    handles = []
    failure = None
    ready = None
    receipt = None
    status = lambda phase, **fields: dump(case / 'STATUS.json', {
        'phase': phase, 'utc': utc(), 'mode': mode, 'GPU': gpu,
        'attempt': output.name, **fields})

    def stop(name):
        proc = children.get(name)
        if proc is None or proc.poll() is not None:
            return
        row = next(value for value in registry if value['name'] == name)
        stop_registered_child(proc, row, gpu, output)

    try:
        status('PREFLIGHT')
        descriptor_budget = configure_descriptors()
        authorization = read(protocol['study_controller_root'] + '/AUTHORIZATION.json')
        if authorization.get('allowed_physical_gpus') != [0, 1]:
            raise RuntimeError('Study authorization must name exactly GPU0 and GPU1')
        if authorization.get('coexistence_allowed') is not False:
            raise RuntimeError('Study-wide exclusive GPU authorization is required')
        if protocol.get('coexistence_allowed') is not False or protocol.get('external_coexistence_allowed') is not False:
            raise RuntimeError('Case coexistence is forbidden')
        if sha(case / 'MODEL_PROFILE.json') != protocol['model_profile_sha256']:
            raise RuntimeError('Model profile changed after case freeze')
        if sha(case / 'WORKLOAD.json') != protocol['workload_sha256']:
            raise RuntimeError('Workload changed after case freeze')
        if not protocol.get('client_sha256') or sha(Path(protocol['study_controller_root']) / 'replay_client.py') != protocol['client_sha256']:
            raise RuntimeError('Replay client changed after case freeze')
        suite = read(case / 'SUITE_SPEC.json')
        for relative, expected in suite['candidate_hashes'].items():
            if sha(case / 'candidate_source' / relative) != expected:
                raise RuntimeError('Candidate source changed after case freeze: ' + relative)
        dump(output / 'ASSET_PREFLIGHT.json', _verify_assets(protocol))
        profile = read(case / 'MODEL_PROFILE.json')
        base = read(R / 'FREEZE.json')
        study = Path(protocol['study_controller_root'])
        study_prepare = study / 'PREPARE.json'
        prepared = read(study_prepare if study_prepare.is_file() else (R / 'PREPARE.json'))
        library = read(base['runtime']['library_contract'])
        env = os.environ.copy()
        for key in base['runtime']['reuse_only']:
            env[key] = library[key]
        env.update(base['runtime']['new_environment_variables'])
        repo = Path(profile.get('repo', prepared['repo']))
        paths = [
            str(case / 'programs'),
            str(study),
            str(study / 'runtime_assets'),
            str(case / 'runtime_repo'),
            str(repo),
            str(repo / 'third_party/vllm'),
            prepared['sklearn_deps'],
            prepared['support_deps'],
        ]
        env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
                   TOKENIZERS_PARALLELISM='false', STUDY_GPU=str(gpu), STUDY_ARM=arm,
                   STUDY_C_VERSION=protocol['C_version'], CUDA_DEVICE_ORDER='PCI_BUS_ID')
        python = prepared['python']
        os.sched_setaffinity(0, set(protocol['cpu_affinity'][arm]))

        def spawn(name, command, mask):
            child_env = {**env, 'CUDA_VISIBLE_DEVICES': mask,
                         'STUDY_OUTPUT_DIR': str(output), 'STUDY_ATTEMPT': output.name}
            stdout = (output / (name + '.stdout.log')).open('x')
            stderr = (output / (name + '.stderr.log')).open('x')
            handles.extend((stdout, stderr))
            cwd = study if (study).is_dir() else R
            proc = subprocess.Popen(command, env=child_env, cwd=cwd,
                                    stdout=stdout, stderr=stderr, start_new_session=True)
            row = {**bind_spawn(proc, command, mask), 'name': name,
                   'cuda_visible_devices': mask, 'utc': utc()}
            registry.append(row)
            children[name] = proc
            limits = Path('/proc') / str(proc.pid) / 'limits'
            match = re.search(r'^Max open files\s+(\d+)\s+(\d+)', limits.read_text(), re.M)
            if not match or int(match[1]) < 65536:
                raise RuntimeError('Owned process did not inherit descriptor budget')
            row['fd_soft_limit'] = int(match[1])
            row['fd_hard_limit'] = int(match[2])
            dump(output / 'OWNED_PROCESSES.json', registry)
            dump(output / 'processes.json', [{**value, 'proc_start_ticks': value['startticks']}
                                             for value in registry])
            return proc

        while (lambda value: value.f_bavail * value.f_frsize)(os.statvfs(study)) < protocol['minimum_free_disk_bytes']:
            status('WAITING_DISK_SPACE', required_free_bytes=protocol['minimum_free_disk_bytes'])
            if (study / 'HOLD.json').exists():
                raise RuntimeError('HOLD while waiting for disk space')
            time.sleep(10)
        uuid = protocol['arm_devices'][arm]['gpu_uuid']
        initial = require_gpu_idle(gpu, uuid)
        dump(output / 'GPU_IDLE_PREFLIGHT.json', {
            'gate': 'PASS', 'observed': initial, 'required_memory_used_MiB': 0,
            'required_utilization_percent': 0, 'required_compute_processes': 0,
            'coexistence_allowed': False, 'external_processes_not_signaled': True,
        })
        port_receipt = wait_for_ports([protocol['http_ports'][arm], protocol['prediction_ports'][arm]],
                                      status, study / 'HOLD.json')
        dump(output / 'CONTROL_PORT_PREFLIGHT.json', port_receipt)
        with SerializedStartup(study, status):
            dump(output / 'GPU_IDLE_STARTUP_SLOT.json', {
                'gate': 'PASS', 'observed': require_gpu_idle(gpu, uuid),
                'coexistence_allowed': False, 'external_processes_not_signaled': True,
            })
            dump(output / 'CONTROL_PORT_STARTUP_SLOT.json',
                 wait_for_ports([protocol['http_ports'][arm], protocol['prediction_ports'][arm]],
                                status, study / 'HOLD.json'))
            if mode != 'capacity':
                status('PREDICTOR_START')
                predictor = spawn('predictor', [python, str(case / 'programs/predictor_server.py'),
                                                str(R), str(case), arm], '')
                budget = StartupBudget(time.monotonic())
                while True:
                    if predictor.poll() is not None:
                        raise RuntimeError('Predictor startup failed')
                    try:
                        with socket.create_connection(('127.0.0.1', protocol['prediction_ports'][arm]), timeout=1):
                            break
                    except OSError:
                        monitor_loading(predictor, budget, output, status, 'PREDICTOR_LOADING')
                        time.sleep(.25)
            dump(output / 'GPU_IDLE_SERVER_LAUNCH.json', {
                'gate': 'PASS', 'observed': require_gpu_idle(gpu, uuid),
                'coexistence_allowed': False, 'external_processes_not_signaled': True,
            })
            status('MODEL_LOADING')
            server = spawn('server', server_arguments(protocol, profile, python, case, output), uuid)
            budget = StartupBudget(time.monotonic())
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Model server startup failed')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:' + str(protocol['http_ports'][arm]) + '/health',
                                                timeout=2) as response:
                        if response.status == 200 and (output / 'ENGINE_READY.json').exists():
                            break
                except (OSError, ValueError):
                    pass
                monitor_loading(server, budget, output, status, 'MODEL_LOADING')
                time.sleep(.5)
            ready = read(output / 'ENGINE_READY.json')
            status('ENGINE_READY', resources=ready['resources'])

        if mode == 'capacity':
            if ready['device']['physical_gpu_index'] != gpu or ready['device']['actual_uuid'] != uuid:
                raise RuntimeError('ENGINE_READY device identity mismatch')
        else:
            if ready['resources']['gpu_blocks'] != protocol['resources']['num_gpu_blocks_override']:
                raise RuntimeError('Actual engine B differs from the case override')
            sampler = spawn('sampler', [python, str(study / 'resource_sampler.py'), str(case), str(output)], '')
            client = spawn('client', [python, str(study / 'replay_client.py'), str(case), str(output)], '')
            status('REFERENCE_RUNNING' if mode == 'reference_generation' else 'WINDOW_RUNNING')
            until = time.monotonic() + protocol['cutoff_seconds'] + 600
            while client.poll() is None:
                if (study / 'HOLD.json').exists():
                    raise RuntimeError('HOLD requested; preserving incomplete attempt')
                if server.poll() is not None:
                    raise RuntimeError('Model server exited during workload')
                if sampler.poll() is not None and not (output / 'CLIENT_CUTOFF_SNAPSHOT.json').exists() \
                        and not (output / 'CLIENT_DONE.json').exists():
                    raise RuntimeError('Resource sampler exited before cutoff/client completion')
                if time.monotonic() > until:
                    raise TimeoutError('Client wall limit')
                time.sleep(.2)
            if client.returncode:
                raise RuntimeError('Client failed; raw logs preserved')
            if mode in ('smoke', 'formal', 'ablation'):
                deadline = time.monotonic() + 5
                while not (output / 'WINDOW_SERVER_CUTOFF.json').exists() and time.monotonic() < deadline:
                    time.sleep(.02)
                if not (output / 'WINDOW_SERVER_CUTOFF.json').exists():
                    raise RuntimeError('Server no-drain cutoff receipt missing')
            sampler_deadline = time.monotonic() + 8
            while sampler.poll() is None and time.monotonic() < sampler_deadline:
                time.sleep(.1)
            if sampler.poll() is not None and sampler.returncode:
                raise RuntimeError('Resource sampler failed')
            if not (output / 'RESOURCE_SAMPLER_DONE.json').is_file():
                raise RuntimeError('Resource sampler did not finish its cutoff telemetry')
    except BaseException as error:
        failure = {'error': repr(error), 'traceback': traceback.format_exc()}
        dump(output / 'FAILURE.json', failure)
    finally:
        status('CLEANUP')
        for name in ('client', 'server', 'sampler', 'predictor'):
            try:
                stop(name)
            except BaseException as error:
                failure = failure or {'error': repr(error), 'traceback': traceback.format_exc()}
                dump(output / ('CLEANUP_FAILURE_' + name + '.json'), failure)
        for handle in handles:
            handle.close()
        try:
            after = gpu_state(gpu)
            own = {row['pid'] for row in registry}
            remaining = [row for row in after['process_rows'] if row['pid'] in own]
        except BaseException as error:
            failure = failure or {'error': repr(error), 'traceback': traceback.format_exc()}
            after = {'query_error': repr(error)}
            remaining = [{'unknown_owned_process_release': True}]
        receipt = {'gate': 'PASS' if failure is None and not remaining else 'FAIL',
                   'failure': failure, 'GPU': gpu, 'gpu_uuid': UUIDS[gpu], 'mode': mode,
                   'case': str(case), 'attempt': output.name, 'utc': utc(),
                   'processes': [{**row, 'returncode': children[row['name']].poll()} for row in registry],
                   'gpu_released': not remaining, 'remaining_owned_gpu_processes': remaining,
                   'gpu_after': after, 'engine': ready,
                   'descriptor_budget': locals().get('descriptor_budget'),
                   'coexistence_allowed': False, 'external_processes_not_signaled': True}
        dump(output / 'CONTROLLER_RECEIPT.json', receipt)
        dump(output / 'RAW_PROCESS_RECEIPTS.json', receipt['processes'])
        if receipt['gate'] == 'PASS':
            dump(case / 'LAST_CONTROLLER_ATTEMPT.json', {'attempt': output.name,
                                                         'controller_receipt_sha256': sha(output / 'CONTROLLER_RECEIPT.json')})
        status('CLEANUP_COMPLETE' if receipt['gate'] == 'PASS' else 'FAILED_PRESERVED', receipt=receipt)
    if mode == 'capacity':
        observed = ready['resources']['gpu_blocks'] if ready is not None else None
        dump(case / 'CAPACITY.json', {
            'gate': receipt['gate'], 'GPU': gpu, 'gpu_uuid': UUIDS[gpu], 'native_vllm': True,
            'requests_sent': 0, 'B_blocks': observed, 'bytes_per_block': 2097152,
            'KV_bytes': None if observed is None else observed * 2097152,
            'num_gpu_blocks_override': None,
            'profile': {'memory_utilization': .9, 'max_model_len': 8192, 'max_num_seqs': 32,
                        'max_num_batched_tokens': 2048, 'block_size': 16, 'swap_GiB': 1,
                        'tensor_parallel_size': 1, 'enforce_eager': True, 'chunked_prefill': True},
            'actual': ready, 'attempt': output.name,
            'controller_receipt_sha256': sha(output / 'CONTROLLER_RECEIPT.json'),
            'engine_ready_sha256': sha(output / 'ENGINE_READY.json') if (output / 'ENGINE_READY.json').is_file() else None,
        })
    if receipt['gate'] != 'PASS':
        raise RuntimeError('Case failed; evidence preserved: ' + str(output))
    return receipt


if __name__ == '__main__':
    execute(sys.argv[1])
