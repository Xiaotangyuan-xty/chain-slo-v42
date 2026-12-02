"""Observed Anew/Ours1 HTTP server wrapper for stage97."""
import asyncio
from collections import Counter
import functools
import inspect
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    os.replace(temporary, path)


def main():
    root = Path(sys.argv[1]).resolve()
    stage = Path(sys.argv[2]).resolve()
    output_dir = Path(sys.argv[3]).resolve()
    sys.argv = [sys.argv[0]] + sys.argv[4:]
    from model_contract import prepare as bound_prepare
    prepare = bound_prepare(root, stage)
    repo = Path(prepare['repo'])
    sys.path[:0] = [
        str(stage / 'programs'),
        str(root / 'programs'),
        str(stage / 'runtime_repo'),
        str(repo),
        str(repo / 'third_party/vllm'),
        prepare['sklearn_deps'],
        prepare['support_deps'],
    ]
    from gpu2_platform import install

    device_receipt = install(root, stage, shared_backend=False)
    from weight_cache import install_safetensors_redirect
    install_safetensors_redirect(output_dir)
    from safe_statistics import install as install_safe_statistics
    install_safe_statistics(root, stage, output_dir)
    from lifetime_observation import install as install_lifetime
    install_lifetime(root, stage, output_dir)
    import torch
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from vllm.sequence import SequenceGroup
    from natural_generation import install as install_natural_generation
    install_natural_generation(output_dir)
    from vllm.utils import FlexibleArgumentParser
    from jitserve import server
    from jitserve.request_analyzer.graph_context import GraphMatchContext
    from jitserve.scheduler.policy import SLOPolicy
    from jitserve.scheduler.slo_scheduler import SLOScheduler

    protocol = json.loads((stage / 'PROTOCOL.json').read_text())
    from install_suite_runtime import install as install_comparison
    runtime_receipt = install_comparison(
        server, output_dir,
        method=protocol['candidate_version'],
        model_key=protocol['model_key'],
        port=protocol['prediction_ports'][protocol['runtime_arm']],
        predictor_protocol=protocol['predictor_protocol'],
    )
    from scheduler_cpu import install as install_cpu
    schedule_cpu = install_cpu(output_dir)
    if protocol['candidate_version'] != 'native_vllm':
        from native_graph_observation import install as install_graph_observation
        install_graph_observation(server, output_dir, protocol)
    from abc_observation import install_observation
    observation = install_observation(
        server, AsyncLLMEngine, output_dir, protocol['runtime_arm'], root, device_receipt)
    from cutoff_observation import install as install_window
    window = install_window(server, AsyncLLMEngine, output_dir, protocol)

    started = time.monotonic()
    lock = threading.Lock()
    events_path = output_dir / 'server_events.jsonl'
    events_file = events_path.open('x')
    counts = Counter()
    ready_objects = set()
    scheduler_stats = Counter()

    def record(kind, **fields):
        with lock:
            event = {
                'n': counts['events'],
                'kind': kind,
                'monotonic': time.monotonic() - started,
                'wall': time.time(),
                'pid': os.getpid(),
                **fields,
            }
            counts['events'] += 1
            counts[kind] += 1
            events_file.write(json.dumps(event, allow_nan=False, default=str) + '\n')
            events_file.flush()

    def info_fields(info):
        return {
            'info_object': id(info),
            'collection_id': getattr(info, 'collection_id', None),
            'stage_id': getattr(info, 'stage_id', None),
            'request_id': getattr(info, 'request_id', None),
            'cache_output_len': getattr(info, 'output_len', None),
            'chain_reward_input_tokens': getattr(info, 'chain_reward_input_tokens', None),
            'chain_deadline': getattr(info, 'chain_deadline', None),
        }

    def wrap(obj, name, factory):
        original = getattr(obj, name)
        setattr(obj, name, functools.wraps(original)(factory(original)))

    def prediction_submit(original):
        def wrapped(info, prompt, predicted_len=None):
            record('prediction_submit', **info_fields(info))
            result = original(info, prompt, predicted_len)
            record('prediction_submit_return', **info_fields(info))
            return result
        return wrapped

    def prediction_ready(original):
        def wrapped(info, prompt, decoded_len=0):
            record('prediction_worker_begin', decoded_len=decoded_len, **info_fields(info))
            result = original(info, prompt, decoded_len)
            ready_objects.add(id(info))
            record('prediction_ready', decoded_len=decoded_len, **info_fields(info))
            return result
        return wrapped

    def assign(original):
        def wrapped(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            record(
                'sequence_group_assign',
                request_uuid=self.request_id,
                **info_fields(self.request_info),
                snapshot_output_len=self.predict_output_length,
                ready_before_assign=id(self.request_info) in ready_objects,
                arrival_time=self.arrival_time,
                deadline=self.deadline,
            )
            return result
        return wrapped

    def graph_share(original):
        def wrapped(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            numeric = isinstance(result, (int, float)) and math.isfinite(result)
            record(
                'graph_stage_share',
                collection_id=args[3] if len(args) > 3 else kwargs.get('collection_id'),
                stage_id=kwargs.get('stage_id', 0),
                share=result,
                finite=numeric,
                base_graphs=len(self.deepresearch_base_graphs),
                clustering=self.dynamic_clustering.get_cluster_info(),
            )
            return result
        return wrapped

    def graph_completion(original):
        def wrapped(self, collection_id, is_deepresearch, request_input_length, request_output_length):
            before = self.dynamic_clustering.get_cluster_info()
            result = original(self, collection_id, is_deepresearch, request_input_length, request_output_length)
            after = self.dynamic_clustering.get_cluster_info()
            record(
                'graph_completion',
                collection_id=collection_id,
                is_deepresearch=is_deepresearch,
                request_input_length=request_input_length,
                request_output_length=request_output_length,
                finished_before=before['n_requests'],
                finished_after=after['n_requests'],
                clustering=after,
            )
            return result
        return wrapped

    def schedule(original):
        def wrapped(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            _, outputs, _ = result
            scheduled = outputs.scheduled_seq_groups
            preempted = len(outputs.preempted) if hasattr(outputs.preempted, '__len__') else outputs.preempted
            scheduler_stats['ticks'] += 1
            scheduler_stats['official_frames'] += int(self.policy.num_schedule_count % 50 == 0)
            scheduler_stats['scheduled_groups'] += len(scheduled)
            scheduler_stats['prefill_groups'] += sum(x.seq_group.is_prefill() for x in scheduled)
            scheduler_stats['preempted'] += int(preempted or 0)
            scheduler_stats['ignored'] += len(outputs.ignored_seq_groups)
            scheduler_stats['swap_in_block_groups'] += len(getattr(outputs, 'blocks_to_swap_in', {}))
            scheduler_stats['swap_out_block_groups'] += len(getattr(outputs, 'blocks_to_swap_out', {}))
            return result
        return wrapped

    original_init_app = server.init_app

    async def observed_init_app(*args, **kwargs):
        app = await original_init_app(*args, **kwargs)
        if protocol['candidate_version'] == 'native_vllm':
            server.graph_ctx = None
            server.use_prediction = False
            server.use_graph_matching = False
        observation.engine_ready(server.engine)
        dump(output_dir / 'ENGINE_READY.json', {'resources': observation.resources, 'device': device_receipt})
        window.engine = server.engine
        asyncio.create_task(window.watch())

        def snapshot():
            inner = getattr(server.engine, 'engine', server.engine)
            executor = inner.model_executor
            schedulers = inner.scheduler
            return {
                'executor_hooked': getattr(executor, '_v49pro_observed', False),
                'execution_observer': runtime_receipt['execution_observer'],
                'schedule_cpu': schedule_cpu,
                'scheduler_types': [type(s).__module__ + '.' + type(s).__name__ for s in schedulers],
                'candidate_cost_models_present': all(hasattr(s, 'cost_model') for s in schedulers),
                'cost_accepted_samples': sum(
                    s.cost_model.stats.get('samples', s.cost_model.stats.get('accepted_samples', 0))
                    for s in schedulers if hasattr(s, 'cost_model')
                ),
            }

        server._comparison_observation_snapshot = snapshot
        if protocol['candidate_version'] == 'native_vllm':
            prior_completion = server._track_collection_completion

            def observed_completion(*a, **kw):
                res = prior_completion(*a, **kw)
                dump(output_dir / 'LIVE_EXECUTOR_OBSERVATION.json', snapshot())
                return res

            server._track_collection_completion = observed_completion
        dump(output_dir / 'LIVE_EXECUTOR_OBSERVATION.json', snapshot())
        return app

    server.init_app = observed_init_app

    wrap(server, '_maybe_start_prediction', prediction_submit)
    wrap(server, 'predict_and_update_request_info', prediction_ready)
    wrap(SequenceGroup, '__init__', assign)
    wrap(GraphMatchContext, 'calculate_stage_ratio', graph_share)
    wrap(GraphMatchContext, 'track_collection_completion', graph_completion)
    if protocol['candidate_version'] == 'A':
        wrap(SLOScheduler, 'schedule', schedule)

    parser = FlexibleArgumentParser()
    parser.add_argument('--host', type=str, default=None)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--ssl-keyfile', type=str, default=None)
    parser.add_argument('--ssl-certfile', type=str, default=None)
    parser.add_argument('--ssl-ca-certs', type=str, default=None)
    parser.add_argument('--ssl-cert-reqs', type=int, default=0)
    parser.add_argument('--root-path', type=str, default=None)
    parser.add_argument('--disable-prediction', action='store_true')
    parser.add_argument('--disable-graph-matching', action='store_true')
    parser.add_argument('--use-default-length', action='store_true')
    parser.add_argument('--prediction-model-path', type=str, required=True)
    parser.add_argument('--prediction-tokenizer-path', type=str, required=True)
    parser.add_argument('--prediction-port', type=int, default=65433)
    parser.add_argument('--refine-interval', type=int, default=50)
    parser.add_argument('--refine-mode', choices=['conditional', 'literal'], default='conditional')
    parser.add_argument('--disable-online-refinement', action='store_true')
    parser.add_argument('--graph-structure-type', choices=['tot', 'deepresearch'], default='tot')
    parser.add_argument('--graph-matching-mode', choices=['none', 'static', 'online', 'precise'], default='online')
    parser.add_argument('--use-total-deadline', action='store_true')
    parser.add_argument('--use-all-node', action='store_true')
    parser.add_argument('--stage-ratio-method', choices=['execution_time', 'output_length'], default='execution_time')
    parser.add_argument('--log-level', type=str, default='debug')
    parser = AsyncEngineArgs.add_cli_args(parser)
    args = parser.parse_args()
    record(
        'launcher_start',
        args={key: value for key, value in vars(args).items() if 'keyfile' not in key and 'cert' not in key},
        torch_version=torch.__version__,
        torch_cuda=torch.version.cuda,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        source_paths={
            'server': inspect.getfile(server),
            'sequence_group': inspect.getfile(SequenceGroup),
            'scheduler': inspect.getfile(SLOScheduler),
            'policy': inspect.getfile(SLOPolicy),
            'graph': inspect.getfile(GraphMatchContext),
        },
    )
    failure = None
    try:
        asyncio.run(server.run_server(args))
    except BaseException as error:
        failure = {'type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()}
        record('server_exit', failure_type=failure['type'], failure=failure['error'])
    finally:
        graph = getattr(server, 'graph_ctx', None)
        dump(
            output_dir / 'server_audit_summary.json',
            {
                'failure': failure,
                'event_counts': dict(counts),
                'scheduler_stats': dict(scheduler_stats),
                'base_graphs': len(graph.deepresearch_base_graphs) if graph is not None else 0,
                'clustering': graph.dynamic_clustering.get_cluster_info() if graph is not None else None,
                'use_prediction': getattr(server, 'use_prediction', None),
                'use_graph_matching': getattr(server, 'use_graph_matching', None),
                'use_online_refinement': getattr(server, 'use_online_refinement', None),
                'refine_interval': getattr(server, 'refine_interval', None),
                'refine_mode': getattr(server, 'refine_mode', None),
                'use_default_length': getattr(server, 'use_default_length', None),
                'source_paths': {
                    'server': inspect.getfile(server),
                    'sequence_group': inspect.getfile(SequenceGroup),
                    'scheduler': inspect.getfile(SLOScheduler),
                    'policy': inspect.getfile(SLOPolicy),
                    'graph': inspect.getfile(GraphMatchContext),
                },
                'wall': time.time(),
            },
        )
        observation.finalize()
        events_file.close()
    if failure is not None and failure['type'] != 'KeyboardInterrupt':
        raise RuntimeError(failure['error'])


if __name__ == '__main__':
    main()
