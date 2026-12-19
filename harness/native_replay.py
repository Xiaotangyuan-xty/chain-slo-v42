"""Exact-length replay at the single-step output boundary of JITServe ef3ab0c."""
import os
from weakref import WeakKeyDictionary


class NativeReplay:
    def __init__(self, server, checker):
        self.checker = checker
        self.original_stop = checker.maybe_stop_sequence
        # The pinned AsyncLLMEngine forwards the same RequestInfo to SequenceGroup.
        # Weak keys also retire preempted, rejected and disconnected requests.
        self.targets = WeakKeyDictionary()
        build_sampling = server._build_sampling_params
        build_info = server._build_request_info

        def sampling(body):
            # Keep the wire target out of SamplingParams, including its clones.
            target = body.pop("target_output_length")
            params = build_sampling(body)
            if (type(target) is not int or type(params.max_tokens) is not int
                    or not 0 < target <= params.max_tokens or params.ignore_eos is not True
                    or params.min_tokens or params.n != 1 or params.stop or params.stop_token_ids
                    or params.target_output_length is not None):
                raise ValueError("invalid exact-target replay parameters")
            body["target_output_length"] = target
            body["_replay_cap"] = params.max_tokens
            return params

        def request_info(body, client_id):
            target = body.pop("target_output_length")
            body["request_info"]["output_len"] = server.DEFAULT_PREDICTION_LENGTH
            info, prompt = build_info(body, client_id)
            # real_output_len normally copies output_len in the constructor.
            # Leave both public fields at the common prior until QRF updates.
            self.targets[info] = (target, body.pop("_replay_cap"))
            return info, prompt

        server._build_sampling_params = sampling
        server._build_request_info = request_info

    def bind(self, engine):
        processor = engine.output_processor
        if (engine.scheduler_config.num_lookahead_slots != 0
                or self.checker.maybe_stop_sequence is not self.original_stop
                or processor.stop_checker.maybe_stop_sequence.__func__ is not self.original_stop):
            raise RuntimeError("expected native single-step StopChecker")
        process = processor.process_outputs

        def process_outputs(sequence_group, outputs, is_async):
            seq = sequence_group.first_seq
            previous = seq.real_output_len
            # Synchronous, scoped to this sequence; no await or scheduler pass.
            seq.real_output_len = self.targets[sequence_group.request_info][0]
            try:
                return process(sequence_group, outputs, is_async)
            finally:
                seq.real_output_len = previous

        processor.process_outputs = process_outputs
        return dict(cpu_affinity=sorted(os.sched_getaffinity(0)),
                    native_stop=True, stop_checker_overridden=False,
                    exact_target_replay=True, target_binding="output_only", ignore_eos=True)
