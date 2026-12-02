"""Unified Anew/Ours1/native_vllm runtime installation and identity receipts for stage97."""
import atexit
import functools
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

COMMON_NAMES = ('prediction_transport', 'native_tot_adapter',
                'execution_observation', 'shared_prediction')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_common(stage, names=COMMON_NAMES):
    stage = Path(stage)
    common_root = stage / 'common_runtime'
    binding = json.loads((stage / 'SUITE_SPEC.json').read_text())
    loaded = {}
    for name in names:
        if name in sys.modules:
            raise RuntimeError('Fresh process required for common runtime: ' + name)
        path = common_root / (name + '.py')
        expected = binding['common_hashes'][name + '.py']
        if sha(path) != expected:
            raise RuntimeError('Common runtime source hash mismatch: ' + name)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded


def install_chain_metadata(server):
    if getattr(server, '_ours1_chain_metadata_bridge', False):
        raise RuntimeError('Chain metadata bridge already installed')
    previous = server._build_request_info

    @functools.wraps(previous)
    def build(request_dict, client_id):
        nested = dict(request_dict.get('request_info', {}))
        values = {
            name: request_dict.get(name, nested.get(name))
            for name in ('chain_domain', 'chain_task_id', 'chain_online_learning')
        }
        info, prompt = previous(request_dict, client_id)
        if info.request_type == 2 or any(value is not None for value in values.values()):
            if not isinstance(values['chain_domain'], str) or not values['chain_domain']:
                raise ValueError('Collective request is missing chain_domain')
            if not isinstance(values['chain_task_id'], str) or not values['chain_task_id']:
                raise ValueError('Collective request is missing chain_task_id')
            if type(values['chain_online_learning']) is not bool:
                raise ValueError('chain_online_learning must be a Boolean')
            for name, value in values.items():
                setattr(info, name, value)
        return info, prompt

    server._build_request_info = build
    server._ours1_chain_metadata_bridge = True
    return {
        'version': 'ours1-chain-metadata/v1',
        'fields': ['chain_domain', 'chain_task_id', 'chain_online_learning'],
        'wire_fields_preserved_on_RequestInfo': True,
    }


def verify_candidate_sources(stage):
    stage = Path(stage)
    binding = json.loads((stage / 'SUITE_SPEC.json').read_text())
    root = stage / 'candidate_source'
    for relative, expected in binding['candidate_hashes'].items():
        path = root / relative
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError('Ours1 candidate source hash mismatch: ' + relative)
    installer = root / 'programs/ours1/install.py'
    scheduler = root / 'programs/ours1/native_chain.py'
    if not installer.is_file() or not scheduler.is_file():
        raise RuntimeError('Ours1 installer or native scheduler is missing')
    return root / 'programs'


def _scheduler_rows(server, method, expected_type):
    outer = getattr(server, 'engine', None)
    inner = getattr(outer, 'engine', outer)
    schedulers = getattr(inner, 'scheduler', []) if inner is not None else []
    rows = []
    for scheduler in schedulers:
        actual = type(scheduler).__module__ + '.' + type(scheduler).__name__
        if actual != expected_type:
            raise RuntimeError('Unexpected scheduler for ' + method + ': ' + actual)
        policy = getattr(scheduler, 'policy', None)
        if method == 'A' and (type(policy).__module__ != 'jitserve.scheduler.policy'
                              or type(policy).__name__ != 'SLOPolicy'):
            raise RuntimeError('A must use the official SLOPolicy')
        if method == 'native_vllm' and type(policy).__name__ != 'FCFSPolicy':
            raise RuntimeError('native_vllm must use FCFS')
        model = getattr(scheduler, 'cost_model', None)
        stats = getattr(model, 'stats', {}) if model is not None else {}
        rows.append({
            'type': actual,
            'policy': type(policy).__name__,
            'cost_callback_supported': hasattr(model, 'observe_execution'),
            'cost_samples': stats.get('samples', stats.get('accepted_samples', 0)),
        })
    return rows


def install(server, output, *, method, model_key, port,
            predictor_protocol='length_framed_pickle_v1', timeout_seconds=10.):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stage = output.parents[1]
    binding = json.loads((stage / 'SUITE_SPEC.json').read_text())
    if binding['method'] != method or binding['release'] != method:
        raise RuntimeError('Case method/release binding mismatch')
    config = {'port': port, 'predictor_protocol': predictor_protocol,
              'timeout_seconds': timeout_seconds}
    candidate = None
    shared = None
    active = {}
    expected_candidate = {}
    chain_metadata = None

    if method == 'native_vllm':
        common = load_common(stage, ('execution_observation',))
        server.use_prediction = False
        server.use_graph_matching = False
        server.graph_ctx = None
        observation = common['execution_observation'].install(output)
        information = {
            'enabled': False, 'truth_accessed': False,
            'prediction_enabled': False, 'graph_matching_enabled': False,
        }
    else:
        common = load_common(stage)
        from jitserve.scheduler.policy import SLOPolicy
        shared = common['shared_prediction'].install(
            server, SLOPolicy, output, method=method, **config)
        common['native_tot_adapter'].install_server_annotations(server)
        if server.predict_and_update_request_info.__module__ != 'shared_prediction':
            raise RuntimeError('Anew/Ours1 did not receive the common QRF adapter')
        if method == 'Ours1':
            programs = verify_candidate_sources(stage)
            sys.path.insert(0, str(programs))
            installer = importlib.import_module('ours1.install')
            importlib.import_module('ours1.native_chain')
            chain_metadata = install_chain_metadata(server)
            candidate = installer.install(server, output)
            if not isinstance(candidate, dict) or candidate.get('version') != 'Ours1':
                raise RuntimeError('Ours1 installer returned an invalid runtime identity')
            for name in ('ours1', 'ours1.install', 'ours1.native_chain',
                         'ours1.chain_forecast', 'ours1.chain_admission'):
                module = importlib.import_module(name)
                path = Path(module.__file__).resolve()
                relative = str(path.relative_to((stage / 'candidate_source').resolve()))
                if relative not in binding['candidate_hashes']:
                    raise RuntimeError('Unbound Ours1 module loaded: ' + relative)
                if sha(path) != binding['candidate_hashes'][relative]:
                    raise RuntimeError('Loaded Ours1 module SHA mismatch: ' + relative)
                active[name] = {'path': str(path), 'sha256': sha(path)}
                expected_candidate[name] = relative
        if shared.get('protocol') != predictor_protocol or shared.get('QRF_weights_changed') is not False:
            raise RuntimeError('Shared QRF protocol/weights receipt is invalid')
        import vllm.engine.llm_engine as engine
        if getattr(engine.LLMEngine, '_v49pro_execution_observation', False):
            raise RuntimeError('Anew/Ours1 require one fresh common execution observer')
        observation = common['execution_observation'].install(output)
        information = {
            'enabled': False, 'truth_accessed': False,
            'prediction_enabled': True, 'graph_matching_enabled': True,
            'future_arrivals_accessed': False, 'true_execution_times_accessed': False,
        }

    for name, module in common.items():
        active[name] = {'path': module.__file__, 'sha256': sha(module.__file__)}
    common_hashes = {
        str(Path(row['path']).resolve().relative_to(stage.resolve())): row['sha256']
        for name, row in active.items() if name in common
    }
    receipt = {
        'schema': 'ours1-comparison-runtime/v2-anew',
        'release': method,
        'release_commit': binding.get('candidate_commit'),
        'method': method,
        'model_key': model_key,
        'shared_prediction': shared,
        'candidate_receipt': candidate,
        'candidate_scheduler_installed': method == 'Ours1',
        'execution_observer': observation,
        'information_adapter': information,
        'chain_metadata_adapter': chain_metadata,
        'common_hashes': common_hashes,
        'active_modules': active,
        'frozen_candidate_modules_exact': all(
            active[name]['sha256'] == binding['candidate_hashes'][relative]
            for name, relative in expected_candidate.items()
        ),
        'candidate_source_hashes_exact': method != 'Ours1' or bool(expected_candidate),
        'candidate_modules_loaded': method == 'Ours1',
        'prediction_enabled': method in ('A', 'Ours1'),
        'graph_matching_enabled': method in ('A', 'Ours1'),
        'installer_runs_model': False,
        'installer_allocates_GPU': False,
        'install_suite_runtime_sha256': sha(Path(__file__).resolve()),
    }

    def write():
        rows = _scheduler_rows(server, method, binding['expected_scheduler'])
        (output / 'COMPARISON_SUITE_RUNTIME.json').write_text(
            json.dumps({**receipt, 'schedulers': rows}, indent=2, allow_nan=False) + '\n')

    write()
    atexit.register(write)
    return receipt
