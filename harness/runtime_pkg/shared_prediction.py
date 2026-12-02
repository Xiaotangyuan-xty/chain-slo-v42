"""Opt-in shared QRF comparison runtime for Anew and Ours1.

No predictor weights, deadline/SLO, or native reward formula are changed.
Supports Anew's predict_and_update_request_info(info, text, decoded_len=0)
including online conditional refinement and collection priority invalidation.
"""
from collections import Counter
import atexit
import functools
import json
from pathlib import Path
import socket
import threading
import time
import uuid

from prediction_transport import PROTOCOL, recv_frame, send_frame

VERSION = 'shared_framed_dynamic_prediction_anew_v2'


def install(server, policy_class, output=None, *, method, port,
            predictor_protocol, timeout_seconds=10.):
    if method not in ['A', 'Ours1'] or predictor_protocol != PROTOCOL:
        raise ValueError('Explicit method and matching predictor protocol required')
    if not isinstance(port, int) or not 1024 <= port <= 65535 or timeout_seconds <= 0:
        raise ValueError('Invalid local prediction endpoint/timeout')
    if getattr(policy_class, '_shared_v48_prediction', False):
        raise RuntimeError('Shared prediction runtime already installed in this process')

    counts = Counter()
    lock = threading.Lock()
    closed = False
    output = Path(output) if output is not None else None
    stream = (output / 'SHARED_PREDICTION_EVENTS.jsonl').open('x') if output else None

    def log(kind, **fields):
        with lock:
            counts[kind] += 1
            if stream and not closed:
                stream.write(json.dumps({'kind': kind, 'monotonic': time.perf_counter(), **fields}) + '\n')
                stream.flush()

    def update(info, prompt, decoded_len=0):
        identity = uuid.uuid4().hex
        refine_mode = getattr(server, 'refine_mode', 'conditional')
        refine_interval = int(getattr(server, 'refine_interval', 50))
        decoded = [decoded_len] if decoded_len > 0 and refine_mode == 'conditional' else None
        fields = {
            'id': identity,
            'collection_id': info.collection_id,
            'stage_id': info.stage_id,
            'request_id': info.request_id,
            'decoded_len': decoded_len,
        }
        try:
            provider = getattr(server, '_length_oracle_predictor', None)
            if provider is not None:
                result = {'protocol': PROTOCOL, 'id': identity, 'output_len': [provider(info)]}
            else:
                payload = {'protocol': PROTOCOL, 'id': identity, 'prompt': [prompt]}
                if decoded is not None:
                    payload['decoded'] = decoded
                with socket.create_connection(('127.0.0.1', port), timeout=timeout_seconds) as conn:
                    send_frame(conn, payload)
                    result = recv_frame(conn)
            value = result['output_len']
            if result.get('protocol') != PROTOCOL or result.get('id') != identity or len(value) != 1 or not isinstance(value[0], int):
                raise ValueError('Mismatched or invalid predictor response')
            raw_pred = value[0]
            if raw_pred < 0:
                if decoded_len == 0:
                    bound = 1024
                    info.prediction_status = 'fallback_negative'
                    log('prediction_fallback', error_type='NegativeInitialPrediction', **fields)
                else:
                    bound = max(info.output_len, decoded_len + refine_interval)
                    info.prediction_status = 'ready'
                    log('prediction_refine_tail_sparse', prediction=bound, **fields)
            else:
                bound = max(raw_pred, decoded_len + refine_interval) if decoded_len > 0 else raw_pred
                info.prediction_status = 'ready'
                log('prediction_refine' if decoded_len > 0 else 'prediction_success', prediction=bound, **fields)
            info.output_len = bound
            info.prediction_revision = getattr(info, 'prediction_revision', 0) + 1
        except Exception as error:
            if decoded_len == 0:
                info.output_len = 1024
                info.prediction_status = 'fallback_error'
            else:
                info.output_len = max(info.output_len, decoded_len + refine_interval)
            info.prediction_revision = getattr(info, 'prediction_revision', 0) + 1
            log('prediction_fallback', error_type=type(error).__name__, error=str(error), **fields)

    server.predict_and_update_request_info = update

    old_allocation = policy_class.allocation_control

    @functools.wraps(old_allocation)
    def allocation(self, seq_group):
        group = seq_group
        for peer in self.seq_group_dict[group.collection_id]:
            if not isinstance(getattr(type(peer), 'predict_output_length', None), property):
                peer.predict_output_length = peer.request_info.output_len
        return old_allocation(self, group)

    old_priority = policy_class.get_priority

    @functools.wraps(old_priority)
    def priority(self, seq_group):
        group = seq_group
        peers = self.seq_group_dict[group.collection_id]
        signature = tuple(sorted((p.request_id, getattr(p.request_info, 'prediction_revision', 0)) for p in peers))
        revisions = getattr(self, '_prediction_revisions', None)
        if revisions is None:
            self._prediction_revisions = revisions = {}
        if revisions.get(group.collection_id) != signature:
            for peer in peers:
                self.seq_group_slo_dict.pop(peer.request_id, None)
            revisions[group.collection_id] = signature
        return old_priority(self, group)

    old_delete = policy_class.delete_seq_group

    @functools.wraps(old_delete)
    def delete(self, seq_group):
        group = seq_group
        result = old_delete(self, group)
        if not self.seq_group_dict.get(group.collection_id):
            getattr(self, '_prediction_revisions', {}).pop(group.collection_id, None)
        return result

    policy_class.allocation_control = allocation
    policy_class.get_priority = priority
    policy_class.delete_seq_group = delete
    policy_class._shared_v48_prediction = True

    receipt = {
        'version': VERSION,
        'method': method,
        'protocol': PROTOCOL,
        'port': port,
        'timeout_seconds': timeout_seconds,
        'fallback': 1024,
        'QRF_weights_changed': False,
        'native_reward_formula_changed': False,
        'asynchronous': True,
        'conditional_refinement_supported': True,
    }

    def close():
        nonlocal closed
        with lock:
            closed = True
            summary = {**receipt, 'events': dict(counts)}
            if stream:
                stream.flush()
                stream.close()
        if output:
            (output / 'SHARED_PREDICTION_RUNTIME.json').write_text(json.dumps(summary, indent=2) + '\n')

    if output:
        (output / 'SHARED_PREDICTION_RUNTIME.json').write_text(json.dumps({**receipt, 'events': dict(counts)}, indent=2) + '\n')
        atexit.register(close)
    return receipt
