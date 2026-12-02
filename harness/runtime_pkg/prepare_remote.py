"""Case and queue construction for stage97 (Anew vs ours_fixed paired study)."""
import copy
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil

R = Path('/mnt/sda1/xuetianyou-a40/agent-dispatch-experiments/idea1_continuity/idea3_full_jitserve_compare_20261027T121314Z_v1')
S = R / 'stage101_ours_clean_audited_4rate_20261202_v1'
ANEW_REPO = R / 'jitserve_official_anew'
UUIDS = {
    0: 'GPU-ff8c7d5c-f75c-26e1-43de-b40ca283f938',
    1: 'GPU-f5874940-7f3b-ad3e-b810-bc7dda423d1a',
}
GPU_UUIDS = UUIDS
KINDS = ('deepresearch', 'math', 'bbh', 'pubmedqa')
DOMAINS = ('deepresearch', 'mathematics', 'bbh', 'pubmedqa')
FOUR_TOPOS = ((1, 1, 1, 1), (1, 3, 1, 1), (2, 2, 1, 1), (3, 2, 1, 1))
TOPOLOGIES = {domain: FOUR_TOPOS for domain in DOMAINS}
METHODS = ('A', 'Ours1')
ALL_METHODS = ('A', 'Ours1', 'native_vllm')
MODES = ('capacity', 'reference_generation', 'smoke', 'formal', 'ablation')
MODEL_PATH = '/mnt/sda1/Meta-Llama-3.1-8B-Instruct'
CUTOFFS = {'capacity': 90., 'reference_generation': 21600., 'smoke': 300., 'formal': 1800., 'ablation': 1800.}
RATE_SPECS = {
    0.2: (360, 2026120102),
    0.4: (720, 2026120114),
    0.6: (1080, 2026120126),
    0.8: (1440, 2026120138),
}
PAIR_GROUPS = (
    {'group': 1, 'name': 'gpu0_r0p2_pair', 'gpu': 0, 'rate': 0.2, 'N': 360, 'H': 1800.0, 'seed': 2026120102},
    {'group': 2, 'name': 'gpu1_r0p4_pair', 'gpu': 1, 'rate': 0.4, 'N': 720, 'H': 1800.0, 'seed': 2026120114},
    {'group': 3, 'name': 'gpu0_r0p6_pair', 'gpu': 0, 'rate': 0.6, 'N': 1080, 'H': 1800.0, 'seed': 2026120126},
    {'group': 4, 'name': 'gpu1_r0p8_pair', 'gpu': 1, 'rate': 0.8, 'N': 1440, 'H': 1800.0, 'seed': 2026120138},
)
ABLATION_VARIANTS = ()
PORT_OFFSET = {'capacity': 0, 'reference_generation': 200, 'smoke': 400, 'formal': 600, 'ablation': 800}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temporary, path)


def allocation(default_B, fraction=1):
    if not isinstance(default_B, int) or isinstance(default_B, bool) or default_B <= 0:
        raise ValueError('A positive measured block capacity is required')
    value = Fraction(str(fraction))
    if value <= 0 or value > 1:
        raise ValueError('KV allocation fraction must be in (0, 1]')
    blocks = default_B * value.numerator // value.denominator
    if blocks <= 0:
        raise ValueError('Allocation rounds to zero blocks')
    return blocks


def source_hashes(root):
    root = Path(root)
    return {
        str(path.relative_to(root)): sha(path)
        for path in sorted(root.rglob('*'))
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc'
    }


def _task_widths(task):
    if task.get('replay_stages') is not None:
        return [len(stage) for stage in task['replay_stages']]
    if task.get('stage_widths') is not None:
        return list(task['stage_widths'])
    from workloads import stage_widths
    return list(stage_widths(task))


def _stop_tokens(model_path, explicit):
    if explicit is not None:
        values = explicit
    else:
        config = Path(model_path) / 'generation_config.json'
        if not config.is_file():
            raise FileNotFoundError('Pass generation_stop_token_ids or provide native generation_config.json')
        values = read(config)['eos_token_id']
    if isinstance(values, int):
        values = [values]
    values = list(values)
    if not values or not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        raise ValueError('Native EOS/stop token IDs must be a nonempty integer list')
    return values


def _natural_backend_sha(study):
    binding_path = Path(study) / 'SOURCE_BINDING.json'
    if binding_path.is_file():
        digest = read(binding_path).get('natural_stop_backend_sha256')
        if digest:
            return digest
    source = ANEW_REPO / 'third_party/vllm/vllm/engine/output_processor/stop_checker.py'
    if source.is_file():
        return sha(source)
    raise FileNotFoundError('Bind natural_stop_backend_sha256 before preparing cases')


def _safe_statistics_sha(study):
    binding_path = Path(study) / 'SOURCE_BINDING.json'
    if binding_path.is_file():
        value = read(binding_path).get('safe_statistics_source_sha256')
        if value:
            return value
    source = ANEW_REPO / 'jitserve/slo_tracker/slo_tracker.py'
    if source.is_file():
        return sha(source)
    return 'CPU_TEST_SAFE_STATISTICS_SHA256'


def _copy_runtime_programs(study, case):
    runtime = Path(__file__).resolve().parent
    for name in ('install_suite_runtime.py', 'window_server.py', 'abc_observation.py',
                 'natural_generation.py', 'model_contract.py', 'predictor_server.py'):
        source = runtime / name
        if source.is_file():
            shutil.copy2(source, case / 'programs' / name)
    cached = Path(study) / 'runtime_assets/weight_cache.py'
    if cached.is_file():
        shutil.copy2(cached, case / 'programs/weight_cache.py')


def make_case(name, gpu, method, mode, work, default_B=None, fraction=1, rate=None,
              part='main', dataset='realtime', index=0, split='formal', study_root=S,
              model_profile=None, generation_stop_token_ids=None,
              natural_stop_backend_sha256=None, reference_concurrency=16,
              ours1_config=None):
    if gpu not in UUIDS:
        raise ValueError('Only physical GPU0 and GPU1 are authorized')
    if method not in ALL_METHODS or mode not in MODES:
        raise ValueError('Unsupported method or mode')
    if dataset not in ('realtime', 'replay'):
        raise ValueError('Dataset must be realtime or replay')
    if mode == 'capacity':
        if method != 'native_vllm' or default_B is not None or work.get('main') or work.get('warmup'):
            raise ValueError('Capacity is native_vllm-only, has no block override, and sends zero requests')
    else:
        if method == 'native_vllm':
            raise ValueError('native_vllm is reserved for capacity')
        if default_B is None:
            raise ValueError('A same-card measured B is required')
    if mode == 'reference_generation' and (method != 'A' or dataset != 'realtime'):
        raise ValueError('Natural references use A and realtime dataset only')
    if mode in ('smoke', 'formal', 'ablation') and dataset != 'replay':
        raise ValueError('Smoke, formal, and ablation cases use frozen replay dataset')
    if mode in ('formal', 'ablation'):
        expected_n = RATE_SPECS.get(float(rate), (None,))[0]
        if expected_n is None or len(work.get('main', [])) != expected_n or float(work.get('H')) != 1800.:
            raise ValueError('Formal/ablation contract requires rate in RATE_SPECS with matching N and H=1800')

    study = Path(study_root)
    data_name = 'realtime' if mode == 'reference_generation' else dataset
    dataset_root = study / 'data' / data_name
    category = {'capacity': 'capacity', 'reference_generation': 'reference_generation',
                'smoke': 'smoke', 'formal': 'cases', 'ablation': 'ablation'}[mode]
    case = study / category / name
    case.mkdir(parents=True, exist_ok=False)
    for folder in ('programs', 'common_runtime', 'runtime_repo'):
        shutil.copytree(study / 'snapshot' / folder, case / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    _copy_runtime_programs(study, case)
    (case / 'attempts').mkdir()
    (case / 'receipts').mkdir()

    candidate_hashes = {}
    candidate_commit = None
    if method == 'Ours1':
        shutil.copytree(study / 'candidate_source', case / 'candidate_source',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        fit_asset = case / 'candidate_source/assets/OURS1_FIT_MODEL.json'
        public_fit = study / 'assets/OURS1_FIT_MODEL.json'
        if not fit_asset.is_file() and public_fit.is_file():
            fit_asset.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(public_fit, fit_asset)
        candidate_hashes = source_hashes(case / 'candidate_source')
        for required in ('programs/ours1/install.py', 'programs/ours1/native_chain.py',
                         'assets/OURS1_FIT_MODEL.json'):
            if required not in candidate_hashes:
                raise FileNotFoundError('Missing Ours1 candidate asset: ' + required)
        binding_path = study / 'SOURCE_BINDING.json'
        if binding_path.is_file():
            binding = read(binding_path)
            expected = binding.get('ours1_candidate_hashes', binding.get('candidate_hashes'))
            if expected is not None and expected != candidate_hashes:
                raise RuntimeError('Ours1 candidate bytes differ from SOURCE_BINDING.json')
            candidate_commit = binding.get('ours1_commit', binding.get('candidate_commit'))
        dump(case / 'CANDIDATE_SOURCE_HASHES.json', candidate_hashes)

    if model_profile is None:
        profile_path = study / 'runtime_assets/MODEL_PROFILE.json'
        model_profile = read(profile_path)
    profile = copy.deepcopy(model_profile)
    profile['repo'] = str(ANEW_REPO)
    if profile.get('model_path') != MODEL_PATH:
        raise ValueError('Only bound Llama-3.1-8B-Instruct model is allowed')
    blocks = None if mode == 'capacity' else allocation(default_B, fraction)
    profile['resources'].update({
        'num_gpu_blocks_override': blocks,
        'gpu_memory_utilization': .90,
        'swap_space_gib': 1.,
        'max_num_seqs': 32,
        'max_num_batched_tokens': 2048,
        'max_model_len': 8192,
        'block_size': 16,
        'tensor_parallel_size': 1,
        'enable_chunked_prefill': True,
        'enforce_eager': True,
    })
    profile['expected_resource_caps'].update({
        'block_size': 16, 'max_num_seqs': 32, 'max_num_batched_tokens': 2048,
        'max_model_len': 8192, 'single_engine': True, 'native_executor': True,
        'model_path': MODEL_PATH, 'enable_chunked_prefill': True, 'enforce_eager': True,
    })
    if blocks is None:
        profile['expected_resource_caps'].pop('gpu_blocks', None)
    else:
        profile['expected_resource_caps']['gpu_blocks'] = blocks
    profile['gpu_KV_bytes'] = None if blocks is None else blocks * 2097152
    profile['CPU_swap_bytes'] = 1073741824
    profile['resource_binding'] = {
        'GPU': gpu, 'gpu_uuid': UUIDS[gpu], 'explicit_fixed_allocation': blocks is not None,
        'external_coexistence_allowed': False, 'coexistence_allowed': False,
        'strict_zero_MiB_and_idle_required': True,
    }
    dump(case / 'MODEL_PROFILE.json', profile)

    public = []
    if mode != 'capacity':
        for kind in KINDS:
            for source_split in {split, 'warmup'}:
                path = dataset_root / 'data/prepared' / (kind + '_' + source_split + '.json')
                if path.is_file():
                    public.extend(read(path))
    taskmap = {task['id']: task for task in public}
    for job in work.get('main', []) + work.get('warmup', []):
        if job['task_id'] not in taskmap:
            raise KeyError('Workload task missing from prepared data: ' + job['task_id'])
    stage_counts = {str(job['collection_id']): _task_widths(taskmap[job['task_id']])
                    for job in work.get('main', []) + work.get('warmup', [])}

    arm = 'C' if method == 'Ours1' else 'A'
    port = 21000 + gpu * 2000 + PORT_OFFSET[mode] + index * 2
    if port + 1 >= 32768:
        raise ValueError('Control port collides with ephemeral range')
    asset_path = study / 'runtime_assets/ASSET_VERIFICATION.json'
    asset_receipt = str(asset_path) if asset_path.is_file() else None
    cutoff = CUTOFFS[mode]
    protocol = {
        'schema': 'stage97-anew-vs-ours-fixed-case/v1',
        'study_root': str(dataset_root),
        'study_controller_root': str(study),
        'dataset_name': data_name,
        'workload_kind': 'four_domain_four_topologies',
        'mode': mode,
        'data_split': split,
        'workflow_mode': 'frozen_replay' if data_name == 'replay' else 'realtime',
        'experiment_part': part,
        'experiment_method': method,
        'rate': rate,
        'default_B_blocks': default_B,
        'B_blocks': blocks,
        'KV_fraction': float(fraction),
        'CPU_swap_GiB': 1,
        'model_key': 'llama8',
        'model_path': MODEL_PATH,
        'candidate_version': method,
        'runtime_arm': arm,
        'C_version': 'ours1_clean_audited_v5' if method == 'Ours1' else 'official_anew_ef3ab0c',
        'release_version': method,
        'release_commit': candidate_commit if method == 'Ours1' else 'ef3ab0c3f3cf42baa6dc3f928bee7675c2efa0c6',
        'ours1_config': dict(ours1_config) if isinstance(ours1_config, dict) else {},
        'cutoff_seconds': cutoff,
        'no_drain': mode in ('smoke', 'formal', 'ablation'),
        'reference_concurrency': reference_concurrency,
        'http_ports': {arm: port},
        'prediction_ports': {arm: port + 1},
        'predictor_protocol': 'length_framed_pickle_v1',
        'safe_statistics_source_sha256': _safe_statistics_sha(study),
        'lifetime_observation_sha256': sha(case / 'programs/lifetime_observation.py'),
        'cpu_affinity': {arm: list(range(8, 24)) if gpu == 0 else list(range(32, 48))},
        'expected_resource_caps': profile['expected_resource_caps'],
        'model_profile_sha256': sha(case / 'MODEL_PROFILE.json'),
        'arm_devices': {arm: {'physical_gpu_index': gpu, 'gpu_uuid': UUIDS[gpu],
                              'authorization_file': 'DEVICE_AUTHORIZATION.json'}},
        'resources': {**profile['resources'], 'physical_gpu_index': gpu, 'gpu_uuid': UUIDS[gpu],
                      'gpu_kv_tokens': None if blocks is None else blocks * 16,
                      'device_must_be_authorized_and_idle_required': True},
        'stage_counts': stage_counts,
        'requests_per_stage': stage_counts,
        'asset_receipt': asset_receipt,
        'asset_receipt_sha256': sha(asset_path) if asset_receipt else None,
        'coexistence_allowed': False,
        'external_coexistence_allowed': False,
        'minimum_free_disk_bytes': 12 * 1024**3,
        'transport_contract': {'file_descriptor_soft_limit': 65536, 'connector_limit': 0,
                               'force_close': True, 'automatic_HTTP_retry': False},
        'adapter_contract': {
            'gold_never_in_model_prompts': True,
            'actual_parent_outputs': mode == 'reference_generation',
            'same_frozen_real_trace': data_name == 'replay',
            'reference_generation_never_enters_fit_or_online_donor': True,
            'warmup_chain_online_learning': False,
            'main_chain_online_learning': True,
        },
        'generation': {'ignore_eos': False, 'skip_special_tokens': True,
                       'stop_token_ids': _stop_tokens(MODEL_PATH, generation_stop_token_ids),
                       'top_k': 1, 'seed_rule': '42 + request_id + 100*stage_id',
                       'arrival_rate': rate},
    }
    dump(case / 'WORKLOAD.json', work)
    protocol['workload_sha256'] = sha(case / 'WORKLOAD.json')
    client = Path(__file__).resolve().parent / 'replay_client.py'
    protocol['client_sha256'] = sha(client) if client.is_file() else None
    dump(case / 'PROTOCOL.json', protocol)
    dump(case / 'DEVICE_AUTHORIZATION.json', {
        'physical_gpu_index': gpu, 'gpu_uuid': UUIDS[gpu],
        'allowed_physical_gpu_indices': [gpu], 'external_processes_may_be_signaled': False,
    })
    natural_sha = natural_stop_backend_sha256 or _natural_backend_sha(study)
    common_hashes = {
        name: sha(case / 'common_runtime' / name)
        for name in ('prediction_transport.py', 'native_tot_adapter.py',
                     'execution_observation.py', 'shared_prediction.py')
    }
    suite = {
        'schema': 'ours1-suite-runtime/v1', 'method': method, 'release': method,
        'candidate_commit': candidate_commit, 'candidate_hashes': candidate_hashes,
        'common_hashes': common_hashes,
        'natural_stop_backend_sha256': natural_sha,
        'expected_scheduler': {
            'A': 'jitserve.scheduler.slo_scheduler.SLOScheduler',
            'Ours1': 'ours1.native_chain.NativeChainScheduler',
            'native_vllm': 'vllm.core.scheduler.Scheduler',
        }[method],
        'shared_qrf_required': method in METHODS,
        'graph_matching_required': method in METHODS,
        'candidate_scheduler_installed': method == 'Ours1',
    }
    dump(case / 'SUITE_SPEC.json', suite)
    dump(case / 'CASE_SPEC.json', {
        'schema': 'ours1-case-identity/v1', 'name': name, 'experiment_method': method,
        'part': part, 'mode': mode, 'GPU': gpu, 'gpu_uuid': UUIDS[gpu], 'rate': rate,
        'default_B': default_B, 'B_blocks': blocks, 'dataset': data_name,
        'workload_sha256': protocol['workload_sha256'],
        'protocol_sha256': sha(case / 'PROTOCOL.json'),
        'model_profile_sha256': protocol['model_profile_sha256'],
    })
    return case


def write_queue(phase, queue, study_root=S):
    if phase not in ('capacity', 'reference', 'smoke', 'formal', 'ablation'):
        raise ValueError('Unknown phase')
    if set(queue) != {'0', '1'}:
        raise ValueError('Queues must explicitly address GPU0 and GPU1')
    for gpu, rows in queue.items():
        for row in rows:
            case = Path(row['case'])
            spec = read(case / 'CASE_SPEC.json')
            if spec['GPU'] != int(gpu):
                raise ValueError('Queue card differs from case binding')
            if sha(case / 'PROTOCOL.json') != spec['protocol_sha256']:
                raise ValueError('Case protocol changed before queue freeze')
    path = Path(study_root) / (phase + '_QUEUE.json')
    dump(path, queue)
    return path
