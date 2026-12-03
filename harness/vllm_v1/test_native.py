"""CPU-only test with the real pinned scheduler and synthetic worker output."""

import json
import os
import time
import unittest


@unittest.skipUnless(os.environ.get("OURS1_V1_TEST_MODEL"), "needs the vLLM 0.34 environment and model config")
class NativeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, VllmConfig
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
        from vllm.v1.structured_output import StructuredOutputManager
        from ours1.v1_scheduler import ChainScheduler

        model = ModelConfig(model=os.environ["OURS1_V1_TEST_MODEL"], dtype="float32",
                            max_model_len=256, enforce_eager=True)
        cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
        cache_config.num_gpu_blocks = 64
        cfg = VllmConfig(
            model_config=model,
            device_config=DeviceConfig("cpu"),
            scheduler_config=SchedulerConfig(
                max_model_len=256, is_encoder_decoder=False,
                max_num_seqs=2, max_num_batched_tokens=256, async_scheduling=False,
                scheduler_cls="ours1.v1_scheduler.ChainScheduler",
            ),
            cache_config=cache_config,
        )
        spec = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=128, dtype=torch.float32)
        cache = KVCacheConfig(64, [], [KVCacheGroupSpec(["layer.0"], spec)])
        self.assertIs(cfg.scheduler_config.get_scheduler_cls(), ChainScheduler)
        self.scheduler = ChainScheduler(cfg, cache, StructuredOutputManager(cfg), block_size=16)
        self.deadline = time.time() + 120

    def request(self, rid, *, stage=0, member=0, metadata=True):
        from vllm import SamplingParams
        from vllm.v1.request import Request

        fields = dict(chain_id="test", domain="bbh", stage=stage, member=member,
                      stage_widths=[2, 1], deadline_unix_s=self.deadline,
                      generation_caps=[1, 1])
        params = SamplingParams(max_tokens=1, extra_args={"ours1": json.dumps(fields)} if metadata else None)
        return Request(rid, [10, 11, 12], params, None)

    def finish_step(self, step):
        from vllm.v1.outputs import ModelRunnerOutput

        ids = list(step.num_scheduled_tokens)
        self.scheduler.update_from_output(step, ModelRunnerOutput(
            req_ids=ids, sampled_token_ids=[[20] for _ in ids],
        ))

    def test_native_cohort_barrier_and_cleanup(self):
        s = self.scheduler
        s.add_request(self.request("a"))
        self.assertEqual(s.schedule().num_scheduled_tokens, {})
        self.assertEqual([r.request_id for r in s.waiting], ["a"])
        s.add_request(self.request("b", member=1))
        first = s.schedule()
        self.assertEqual(set(first.num_scheduled_tokens), {"a", "b"})
        self.finish_step(first)
        self.assertEqual(len(s.workflow_planner.chains["test"].observed[0]), 2)
        s.add_request(self.request("c", stage=1))
        last = s.schedule()
        self.assertEqual(set(last.num_scheduled_tokens), {"c"})
        self.finish_step(last)
        self.assertFalse(s.workflow_planner.bindings)
        self.assertFalse(s.workflow_planner.chains)
        self.assertFalse(s.requests)

    def test_abort_parked_member_and_keep_ordinary_requests_native(self):
        from vllm.v1.request import RequestStatus

        s = self.scheduler
        s.add_request(self.request("a"))
        s.add_request(self.request("plain", metadata=False))
        step = s.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"plain"})
        self.finish_step(step)
        self.assertEqual([r.request_id for r in s.waiting], ["a"])
        s.finish_requests("a", RequestStatus.FINISHED_ABORTED)
        self.assertFalse(s.requests)
        self.assertFalse(s.workflow_planner.chains)

    def test_native_token_budget_can_split_an_admitted_cohort(self):
        s = self.scheduler
        # The whole two-member cohort fits the workset, but only one
        # three-token prompt fits in the native scheduler's first step.
        s.max_num_scheduled_tokens = 3
        s.add_request(self.request("a"))
        s.add_request(self.request("b", member=1))
        step = s.schedule()
        self.assertEqual(set(step.num_scheduled_tokens), {"a"})
        self.assertEqual([r.request_id for r in s.waiting], ["b"])
        self.finish_step(step)
        followup = s.schedule()
        self.assertEqual(set(followup.num_scheduled_tokens), {"b"})
        self.finish_step(followup)
        self.assertEqual(len(s.workflow_planner.chains["test"].observed[0]), 2)
        self.assertFalse(s.requests)


if __name__ == "__main__":
    unittest.main()
