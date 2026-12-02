"""Restore EOS only for requests without an explicit frozen replay target."""
import atexit
import hashlib
import inspect
import json
from pathlib import Path


def natural_stop(checker, seq, new_char_count, sampling_params, lora_req, status):
    if seq.get_output_len() < sampling_params.min_tokens:
        return
    if seq.get_len() > checker._get_max_model_len(lora_req):
        seq.status = status.FINISHED_LENGTH_CAPPED
        return
    last = seq.get_last_token_id()
    if not sampling_params.ignore_eos and last == seq.eos_token_id:
        if new_char_count and not sampling_params.include_stop_str_in_output:
            seq.output_text = seq.output_text[:-new_char_count]
        seq.status = status.FINISHED_STOPPED
        seq.stop_reason = last
        return
    if last in (sampling_params.stop_token_ids or ()):
        if new_char_count and not sampling_params.include_stop_str_in_output:
            seq.output_text = seq.output_text[:-new_char_count]
        seq.status = status.FINISHED_STOPPED
        seq.stop_reason = last
        return
    reason = checker._check_stop_strings(seq, new_char_count, sampling_params)
    if reason is not None:
        seq.status = status.FINISHED_STOPPED
        seq.stop_reason = reason
        return
    if seq.get_output_len() >= sampling_params.max_tokens:
        seq.status = status.FINISHED_LENGTH_CAPPED


def install(output):
    from vllm.engine.output_processor.stop_checker import StopChecker
    from vllm.sequence import SequenceStatus
    output = Path(output)
    stage = output.parents[1]
    binding = json.loads((stage / 'SUITE_SPEC.json').read_text())
    source = Path(inspect.getfile(StopChecker))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != binding['natural_stop_backend_sha256']:
        raise RuntimeError('Native stop-checker source changed after case freeze')
    if getattr(StopChecker, '_natural_generation_restored', False):
        raise RuntimeError('Natural generation adapter requires a fresh process')

    def replay_stop(checker, seq, sampling_params, lora_req):
        target = sampling_params.target_output_length
        if type(target) is not int or not 1 <= target <= sampling_params.max_tokens:
            raise ValueError('Invalid explicit replay length')
        if sampling_params.min_tokens > target:
            raise ValueError('Replay target below minimum generation length')
        count = seq.get_output_len()
        if count > target:
            raise ValueError('Replay generation overshot frozen target')
        if seq.get_len() > checker._get_max_model_len(lora_req):
            raise ValueError('Replay generation exceeded context boundary')
        if count == target:
            seq.status = SequenceStatus.FINISHED_STOPPED
            seq.stop_reason = seq.eos_token_id

    receipt = {'version': 'natural_and_exact_frozen_replay_v2',
               'original_source': str(source), 'original_source_sha256': digest,
               'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'natural_calls': 0, 'explicit_target_calls': 0,
               'completed_exact_replay_requests': 0,
               'explicit_target_bound_directly_from_sampling_params': True,
               'early_terminators_do_not_shorten_replay': True,
               'request_info_real_output_len_untouched': True,
               'frozen_policy_changed': False, 'model_kernel_changed': False,
               'explicit_replay_target_semantics_changed': False}

    def maybe_stop(self, seq, new_char_count, sampling_params, lora_req=None):
        if sampling_params.target_output_length is not None:
            receipt['explicit_target_calls'] += 1
            replay_stop(self, seq, sampling_params, lora_req)
            if seq.status == SequenceStatus.FINISHED_STOPPED:
                receipt['completed_exact_replay_requests'] += 1
            return
        receipt['natural_calls'] += 1
        return natural_stop(self, seq, new_char_count, sampling_params, lora_req, SequenceStatus)

    StopChecker.maybe_stop_sequence = maybe_stop
    StopChecker._natural_generation_restored = True

    def write():
        if output.exists():
            (output / 'NATURAL_GENERATION_ADAPTER.json').write_text(
                json.dumps(receipt, indent=2) + '\n')

    write()
    atexit.register(write)
    return receipt
