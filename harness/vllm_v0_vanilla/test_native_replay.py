"""Exercise the pinned artifact's real output processor on CPU, without model weights."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("OURS_ARTIFACT_FIT"), "requires the pinned artifact venv")
class NativeReplayTests(unittest.TestCase):
    def setUp(self):
        from jitserve import server
        from vllm.engine.output_processor.single_step import SingleStepOutputProcessor
        from vllm.engine.output_processor.stop_checker import StopChecker
        from native_replay import NativeReplay

        self.server = server
        self.stop = StopChecker.maybe_stop_sequence
        for key in ("_build_sampling_params", "_build_request_info"):
            self.addCleanup(setattr, server, key, getattr(server, key))
        self.binding = NativeReplay(server, StopChecker)
        config = NS(num_lookahead_slots=0)
        self.processor = SingleStepOutputProcessor(
            config, None, [], None, StopChecker(8192, lambda seq: None))
        self.engine = NS(scheduler_config=config, output_processor=self.processor)

    def group(self, target, **overrides):
        from vllm.sequence import Sequence, SequenceGroup

        sampling = dict(max_tokens=1056, ignore_eos=True, temperature=0, n=1)
        sampling.update(overrides)
        body = dict(request_info=dict(request_type=1, collection_id=7, deadline=32,
                                      prompt="ok", input_len=3, output_len=target),
                    slo_constraint=[.8, .08, 32], sampling_params=sampling,
                    target_output_length=target)
        params = self.server._build_sampling_params(body)
        info, _ = self.server._build_request_info(body, 0)
        self.assertNotIn("target_output_length", body)
        seq = Sequence(7, dict(prompt="ok", prompt_token_ids=[1, 2, 3]), 16)
        return SequenceGroup("id", [seq], 10., info, params.clone())

    def advance(self, group, asynchronous):
        from vllm.sequence import Logprob
        sample = NS(output_token=9, logprobs={9: Logprob(logprob=-.1)})
        if asynchronous:
            group.first_seq.append_token_id(sample.output_token, sample.logprobs)
        self.processor.process_outputs(group, [NS(samples=[sample])], asynchronous)

    def test_counterfactual_and_native_stop(self):
        from jitserve.scheduler.policy import FCFSPolicy, LASPolicy, SJFPolicy, SLOPolicy
        from vllm.engine.output_processor.stop_checker import StopChecker
        from vllm.sequence import SequenceStatus

        receipt = self.binding.bind(self.engine)
        self.assertTrue(receipt["native_stop"])
        self.assertIs(StopChecker.maybe_stop_sequence, self.stop)
        short, long = self.group(100), self.group(800)
        for group in (short, long):
            self.assertIsNone(group.sampling_params.target_output_length)
            self.assertEqual(group.request_info.output_len, self.server.DEFAULT_PREDICTION_LENGTH)
            self.assertEqual(group.request_info.real_output_len, self.server.DEFAULT_PREDICTION_LENGTH)
            group.request_info.output_len = 128  # identical predictor update
        for _ in range(50):
            self.advance(short, False)
            self.advance(long, True)
        with patch("jitserve.scheduler.policy.time.time", return_value=11.):
            for policy in (FCFSPolicy, SJFPolicy, LASPolicy, SLOPolicy):
                self.assertEqual(policy().get_priority(short), policy().get_priority(long))
        for group, target in ((short, 100), (long, 800)):
            for step in range(50, target):
                self.assertFalse(group.is_finished())
                self.assertEqual(group.first_seq.real_output_len, self.server.DEFAULT_PREDICTION_LENGTH)
                self.advance(group, group is long)
            self.assertEqual(group.first_seq.status, SequenceStatus.FINISHED_STOPPED)
            self.assertEqual(group.first_seq.get_output_len(), target)

    def test_restore_on_error_and_no_orphan_target(self):
        group = self.group(64)
        with patch.object(self.processor, "process_outputs", side_effect=RuntimeError("broken")):
            self.binding.bind(self.engine)
            with self.assertRaisesRegex(RuntimeError, "broken"):
                self.advance(group, False)
        self.assertEqual(group.first_seq.real_output_len, self.server.DEFAULT_PREDICTION_LENGTH)
        del group
        import gc
        gc.collect()
        self.assertEqual(len(self.binding.targets), 0)

    def test_reject_invalid_inputs(self):
        for target in (0, 1057, True, None):
            with self.assertRaises(ValueError):
                self.group(target)
        for options in (dict(ignore_eos=False), dict(stop=["x"]), dict(min_tokens=1),
                        dict(target_output_length=12)):
            with self.assertRaises(ValueError):
                self.group(9, **options)

