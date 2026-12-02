"""Install clean Ours1 (frozen FIT D1 + P_t/KV/Cohort D2 + throttled D3)."""
import atexit
import functools
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time


DECISION_LOG_FILE = 'OURS1_DECISIONS.jsonl'


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _DecisionWriter:
    def __init__(self, stream, queue_size=4096, batch_size=256,
                 flush_interval=1.):
        if queue_size < 4096 or batch_size < 256:
            raise ValueError('Decision writer buffers are below the required bounds')
        self.stream = stream
        self.queue = queue.Queue(maxsize=queue_size)
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.lock = threading.Lock()
        self.closed = False
        self.stop = object()
        self.counts = {'queued': 0, 'written': 0, 'dropped': 0,
                       'writer_errors': 0}
        self.thread = threading.Thread(target=self._run,
                                       name='ours1-decision-writer', daemon=True)
        self.thread.start()

    def enqueue(self, scheduler, event):
        with self.lock:
            if self.closed:
                self.counts['dropped'] += 1
                return
            try:
                self.queue.put_nowait((scheduler, event))
            except queue.Full:
                self.counts['dropped'] += 1
            else:
                self.counts['queued'] += 1

    def snapshot(self):
        with self.lock:
            return dict(self.counts)

    def _error(self):
        with self.lock:
            self.counts['writer_errors'] += 1

    def _write(self, batch):
        if not batch:
            return
        try:
            self.stream.write(''.join(batch))
        except Exception:
            self._error()
        else:
            with self.lock:
                self.counts['written'] += len(batch)

    def _flush(self):
        try:
            self.stream.flush()
        except Exception:
            self._error()

    def _run(self):
        batch = []
        deadline = time.monotonic() + self.flush_interval
        try:
            while True:
                try:
                    item = self.queue.get(
                        timeout=max(0., deadline - time.monotonic()))
                except queue.Empty:
                    item = None
                if item is self.stop:
                    break
                if item is not None:
                    try:
                        scheduler, event = item
                        batch.append(json.dumps(
                            {'scheduler': scheduler, **event},
                            allow_nan=False, separators=(',', ':')) + '\n')
                    except Exception:
                        self._error()
                if len(batch) >= self.batch_size:
                    self._write(batch)
                    batch = []
                now = time.monotonic()
                if now >= deadline:
                    self._write(batch)
                    batch = []
                    self._flush()
                    deadline = now + self.flush_interval
        finally:
            self._write(batch)
            self._flush()
            try:
                self.stream.close()
            except Exception:
                self._error()

    def close(self):
        with self.lock:
            stopping = not self.closed
            self.closed = True
        if stopping:
            self.queue.put(self.stop)
        self.thread.join()


class _Runtime:
    def __init__(self, output, model, ablation_cfg):
        from .native_chain import MODEL_PATH
        self.output = output
        self.model = model
        self.lock = threading.RLock()
        self.schedulers = []
        self.closed = False
        self.decisions = _DecisionWriter(
            (output / DECISION_LOG_FILE).open('x', buffering=1024 * 1024))
        source_root = Path(__file__).resolve().parent
        self.source_hashes = {
            name: _sha256(source_root / name)
            for name in ('native_chain.py', 'chain_forecast.py',
                         'chain_admission.py', 'install.py', '__init__.py')
        }
        self.receipt = {
            'version': 'Ours1',
            'frozen_fit_only': True,
            'online_learning': False,
            'cold_start_probing': False,
            'online_state_loaded': False,
            'source_hashes': self.source_hashes,
            'ablation_config': dict(ablation_cfg),
            'fit': {
                'path': str(MODEL_PATH),
                'sha256': model.fit_sha256,
                'record_count': len(model.fit_records),
            },
            'fit_sha256': model.fit_sha256,
            'fit_record_count': len(model.fit_records),
            'decision_writer': 'async_queue_4096_batch_256_flush_1s',
        }

    def attach(self, scheduler):
        with self.lock:
            index = len(self.schedulers)
            self.schedulers.append(scheduler)
            scheduler.decision_sink = functools.partial(self.decision, index)

    def decision(self, scheduler, event):
        self.decisions.enqueue(scheduler, event)

    def snapshot(self):
        schedulers = []
        for index, scheduler in enumerate(self.schedulers):
            schedulers.append({
                'scheduler': index,
                'active_fit_record_count': scheduler.model.active_fit_record_count,
                'forecast_stats': dict(scheduler.model.stats),
                'v47_counts': dict(scheduler.v47_counts),
            })
        decision_log = self.decisions.snapshot()
        return {
            **self.receipt,
            'decision_log': decision_log,
            'decision_drop_count': decision_log['dropped'],
            'schedulers': schedulers,
        }

    def write_runtime(self):
        encoded = json.dumps(self.snapshot(), indent=2, sort_keys=True,
                             allow_nan=False) + '\n'
        (self.output / 'OURS1_RUNTIME.json').write_text(encoded)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.decisions.close()
            self.write_runtime()


def install(server, output_dir=None, *, output=None):
    if output is not None:
        if output_dir is not None:
            raise ValueError('Specify only one output directory')
        output_dir = output
    if output_dir is None:
        output_dir = os.environ.get('OURS1_OUTPUT_DIR')
    if output_dir is None:
        raise ValueError('An Ours1 output directory is required')
    if getattr(server, '_ours1_installed', False):
        raise RuntimeError('Fresh server process required')

    from . import native_chain
    from .native_chain import NativeChainScheduler
    if getattr(NativeChainScheduler, '_ours1_installed', False):
        raise RuntimeError('Fresh scheduler process required')
    if not native_chain.MODEL_PATH.is_file():
        raise FileNotFoundError(native_chain.MODEL_PATH)
    if not native_chain.MODEL.fit_sha256:
        raise ValueError('Ours1 FIT model must have a non-empty SHA256')
    if native_chain.MODEL.fit_path != native_chain.MODEL_PATH:
        raise ValueError('Loaded FIT model does not match OURS1_FIT_MODEL.json')

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ablation_cfg = dict(native_chain.DEFAULT_CONFIG)
    protocol_path = (output_dir.parents[1] / 'PROTOCOL.json'
                     if len(output_dir.parents) >= 2 else None)
    if protocol_path is not None and protocol_path.is_file():
        proto = json.loads(protocol_path.read_text())
        if isinstance(proto.get('ours1_config'), dict):
            ablation_cfg = native_chain.merge_config(
                ablation_cfg, proto['ours1_config'])
    env_ablation = os.environ.get('OURS1_ABLATION_JSON')
    if env_ablation:
        ablation_cfg = native_chain.merge_config(
            ablation_cfg, json.loads(env_ablation))
    NativeChainScheduler.ablation_config = ablation_cfg

    runtime = _Runtime(output_dir, native_chain.MODEL, ablation_cfg)
    server._ours1_installed = True
    NativeChainScheduler._ours1_installed = True

    import vllm.engine.llm_engine as llm_engine
    llm_engine.SLOScheduler = NativeChainScheduler

    original = server._handle_collective_request

    @functools.wraps(original)
    def collective(info, request_dict, prompt):
        nested = request_dict.get('request_info')
        nested = nested if isinstance(nested, dict) else {}
        stages = int(request_dict.get('num_stages',
                                      nested.get('num_stages', 6)))
        widths = list(request_dict.get('requests_per_stage') or
                      nested.get('requests_per_stage') or [1] * stages)
        if len(widths) != stages:
            raise ValueError('requests_per_stage must match num_stages')
        served = request_dict.get('served_time')
        if served is None:
            served = nested.get('served_time', 0.)
        info.chain_deadline = (time.perf_counter() +
                               float(info.slo_constraint[2]) * stages -
                               float(served))
        info.chain_stage_count = stages
        info.chain_stage_widths = widths
        domain = request_dict.get('chain_domain')
        if domain is None:
            domain = nested.get('chain_domain')
        if domain is None:
            domain = getattr(info, 'chain_domain', None)
        task_id = request_dict.get('chain_task_id')
        if task_id is None:
            task_id = nested.get('chain_task_id')
        if task_id is None:
            task_id = getattr(info, 'chain_task_id', None)
        info.chain_domain = domain
        info.chain_task_id = task_id
        return original(info, request_dict, prompt)

    server._handle_collective_request = collective
    previous_init = NativeChainScheduler.__init__

    @functools.wraps(previous_init)
    def init(self, *args, **kwargs):
        previous_init(self, *args, **kwargs)
        runtime.attach(self)

    NativeChainScheduler.__init__ = init
    runtime.write_runtime()
    atexit.register(runtime.close)
    return dict(runtime.receipt)
