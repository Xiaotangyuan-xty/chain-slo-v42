"""Read-only engine/output observations shared by A, Ours1, and native capacity."""
import atexit
from collections import Counter
import functools
import hashlib
import inspect
import json
from pathlib import Path
import time


class Observation:
    def __init__(self, output_dir, arm, root, device):
        self.path, self.arm, self.root = Path(output_dir), arm, Path(root)
        self.device = device
        self.native = json.loads((self.path.parents[1]/'PROTOCOL.json').read_text())['candidate_version']=='native_vllm'
        self.handle = (self.path / 'common_events.jsonl').open('x')
        self.token_handle = (self.path / 'engine_token_ids.jsonl').open('x')
        self.requests = {}
        self.stats = Counter()
        self.resources = None
        self.engine = None
        self.zero_starts = 0
        self.main = False
        self.closed = False
        self.record('device_identity', **device)
        atexit.register(self.finalize)

    def record(self, kind, **fields):
        self.handle.write(json.dumps({'kind': kind, 'monotonic': time.perf_counter(),
                                      'wall': time.time(), **fields}, default=str, allow_nan=False) + '\n')
        self.handle.flush()

    def engine_ready(self, engine):
        self.engine = engine
        llm = engine.engine
        executor = llm.model_executor
        scheduler = llm.scheduler[0]
        policy = scheduler.policy
        cache = llm.cache_config
        sc = llm.scheduler_config
        model = llm.model_config
        native = type(executor).__module__.startswith('vllm.executor.')
        if self.native:
            assert native and type(scheduler).__module__=='vllm.core.scheduler' and type(scheduler).__name__=='Scheduler'
            assert type(policy).__name__=='FCFSPolicy' and not hasattr(scheduler,'cost_model')
        elif self.arm == 'A':
            assert native, type(executor)
            assert type(scheduler).__module__ == 'jitserve.scheduler.slo_scheduler'
            assert type(scheduler).__name__ == 'SLOScheduler', type(scheduler)
            assert type(policy).__module__ == 'jitserve.scheduler.policy'
            assert type(policy).__name__ == 'SLOPolicy', type(policy)
        elif self.arm == 'C':
            assert native, type(executor)
            assert type(scheduler).__module__ == 'ours1.native_chain', type(scheduler)
            assert type(scheduler).__name__ == 'NativeChainScheduler', type(scheduler)
        else:
            raise RuntimeError('Unknown study runtime arm')
        self.resources = {
            'arm': self.arm, 'native_executor': native,
            'executor_type': f'{type(executor).__module__}.{type(executor).__qualname__}',
            'executor_source': inspect.getfile(type(executor)),
            'scheduler_type': f'{type(scheduler).__module__}.{type(scheduler).__qualname__}',
            'scheduler_source': inspect.getfile(type(scheduler)),
            'policy_type': f'{type(policy).__module__}.{type(policy).__qualname__}',
            'policy_source': inspect.getfile(type(policy)),
            'mechanism_version': getattr(policy, 'version', 'official'),
            'model_path':getattr(model,'model',None),
            'tokenizer_path':getattr(model,'tokenizer',None),
            'gpu_blocks': cache.num_gpu_blocks, 'cpu_blocks': cache.num_cpu_blocks,
            'block_size': cache.block_size, 'swap_space_bytes': cache.swap_space_bytes,
            'max_num_seqs': sc.max_num_seqs, 'max_num_batched_tokens': sc.max_num_batched_tokens,
            'max_model_len': model.max_model_len, 'dtype': str(model.dtype),
            'enforce_eager': model.enforce_eager,
            'single_engine': len(llm.scheduler) == 1,
            'schedule_interval': policy.schedule_interval,
            'search_strategy': getattr(scheduler,'search_strategy',None),
            'max_swaps_per_iter': getattr(scheduler,'max_swaps_per_iter',None),
            'enable_chunked_prefill': sc.chunked_prefill_enabled,
            'enable_prefix_caching': cache.enable_prefix_caching,
        }
        self.record('engine_ready', **self.resources)
        original = executor.execute_model_async
        @functools.wraps(original)
        async def execute(execute_model_req, *args, **kwargs):
            groups = execute_model_req.seq_group_metadata_list if execute_model_req is not None else []
            result = await original(execute_model_req, *args, **kwargs)
            self.stats['execute_calls'] += 1
            self.stats['executed_groups'] += len(groups)
            self.stats['max_executed_batch'] = max(self.stats['max_executed_batch'], len(groups))
            self.stats['over_four_executions'] += int(len(groups) > 4)
            compounds = Counter((self.requests[g.request_id]['phase'], self.requests[g.request_id]['collection_id'],
                                 self.requests[g.request_id]['stage_id']) for g in groups if g.request_id in self.requests)
            self.stats['max_compound_executed'] = max(self.stats['max_compound_executed'], max(compounds.values(), default=0))
            return result
        executor.execute_model_async = execute

    def finalize(self):
        if self.closed:
            return
        data = {'arm': self.arm, 'device': self.device, 'resources': self.resources,
                'stats': dict(self.stats), 'requests': list(self.requests.values()),
                'instrumentation_mode': 'minimal_common', 'observation_only': True, 'scheduling_changes': False if self.arm == 'A' else True}
        if self.engine is not None:
            manager = self.engine.engine.scheduler[0].block_manager
            scheduler = self.engine.engine.scheduler[0]
            if hasattr(scheduler, 'reservation_events'):
                events = scheduler.reservation_events
                with (self.path / 'reservation_events.jsonl').open('x') as f:
                    for e in events:
                        f.write(json.dumps(e) + '\n')
                data['reservation_events'] = len(events)
            data['final_kv_free'] = {'gpu_blocks': manager.get_num_free_gpu_blocks(),
                                     'cpu_blocks': manager.get_num_free_cpu_blocks()}
        p = self.path / 'common_audit_summary.json'
        p.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + '\n')
        self.handle.close()
        self.token_handle.close()
        self.closed = True


def install_observation(server, engine_cls, output_dir, arm, root, device):
    observation = Observation(output_dir, arm, root, device)
    original = engine_cls.generate
    @functools.wraps(original)
    async def generate(self, prompt, request_info, sampling_params, request_id, *args, **kwargs):
        c, s, member = (request_info.collection_id, request_info.stage_id, request_info.request_id)
        phase = 'warmup' if request_info.client_id == 900000 else 'main'
        generation = {k: getattr(sampling_params, k, None) for k in
                      ['temperature', 'top_p', 'top_k', 'seed', 'ignore_eos', 'max_tokens',
                       'min_tokens', 'target_output_length', 'n', 'stop_token_ids', 'skip_special_tokens']}
        row = {'request_uuid': request_id, 'phase': phase, 'collection_id': c,
               'stage_id': s, 'request_id': member, 'request_type': int(request_info.request_type),
               'prompt_sha256': hashlib.sha256(str(prompt).encode()).hexdigest(),
               'generation': generation, 'received_slo': list(request_info.slo_constraint),
               'start_monotonic': time.perf_counter(), 'finished': False}
        observation.requests[request_id] = row
        observation.record('request_start', **row)
        async for output in original(self, prompt, request_info, sampling_params, request_id, *args, **kwargs):
            if output.finished:
                row.update(finished=True, finish_monotonic=time.perf_counter(),
                           prompt_tokens=len(output.prompt_token_ids),
                           prompt_token_ids_sha256=hashlib.sha256(json.dumps(list(output.prompt_token_ids)).encode()).hexdigest(),
                           output_tokens=sum(len(x.token_ids) for x in output.outputs),
                           finish_reasons=[x.finish_reason for x in output.outputs],
                           stop_reasons=[x.stop_reason for x in output.outputs],
                           token_ids_sha256=hashlib.sha256(json.dumps(
                               [list(x.token_ids) for x in output.outputs]).encode()).hexdigest())
                observation.token_handle.write(json.dumps({
                    'request_uuid': request_id, 'phase': phase, 'collection_id': c,
                    'stage_id': s, 'request_id': member,
                    'prompt_token_ids': list(output.prompt_token_ids),
                    'output_token_ids': [list(x.token_ids) for x in output.outputs],
                    'prompt_token_ids_sha256': row['prompt_token_ids_sha256'],
                    'output_token_ids_sha256': row['token_ids_sha256']}) + '\n')
                observation.token_handle.flush()
                observation.record('request_finish', **row)
            yield output
    engine_cls.generate = generate
    return observation
