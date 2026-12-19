"""CPU lifecycle tests for bounded, idle-only rescue on the JITServe artifact."""
import asyncio
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch


@unittest.skipUnless(os.environ.get("OURS_ARTIFACT_FIT"), "needs JITServe artifact and mixed FIT bank")
class IdleRescueTests(unittest.TestCase):
    def setUp(self):
        import anew_policy_entry_tp as entry
        from jitserve import server
        from vllm.config import CacheConfig, SchedulerConfig
        from vllm.engine import llm_engine
        from vllm.engine.output_processor.stop_checker import StopChecker
        from ours_jitserve import ArtifactChainScheduler, verify_ours

        self.deliver = __import__("ours_jitserve").deliver_expired
        repo = Path(server.__file__).resolve().parents[1]
        checker = StopChecker.maybe_stop_sequence
        for obj, keys in [(server, ("engine", "_build_request_info", "_is_dropped", "_refine_online", "json", "init_app")),
                          (server.AsyncLLMEngine, ("engine_step", "from_engine_args")),
                          (llm_engine.LLMEngine, ("__init__",)),
                          (ArtifactChainScheduler, ("_init_model_config", "_init_fit_path", "_init_idle_rescue",
                                                   "_init_rescue_ttl_seconds"))]:
            for key in keys:
                self.addCleanup(setattr, obj, key, vars(obj).get(key, getattr(obj, key)))
        environment = patch.dict(os.environ, {"OURS_ARTIFACT_IDLE_RESCUE": "1", "OURS_ARTIFACT_RESCUE_TTL": "60"})
        environment.start()
        self.addCleanup(environment.stop)
        with patch.object(entry, "masked_uuids", return_value=("test",)):
            entry.install(repo, Path(os.devnull), "test", "ours")
        hf = SimpleNamespace(num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
                             intermediate_size=14336, num_key_value_heads=8, vocab_size=128256)
        ArtifactChainScheduler._init_model_config = SimpleNamespace(
            dtype=SimpleNamespace(itemsize=2), hf_config=hf)
        cache = CacheConfig(block_size=16, gpu_memory_utilization=.9, swap_space=8,
                            cache_dtype="auto", is_attention_free=False)
        cache.num_gpu_blocks, cache.num_cpu_blocks = 28214, 4096
        config = SchedulerConfig("generate", 512, 128, 8192, enable_chunked_prefill=True)
        self.scheduler = ArtifactChainScheduler(config, cache, None)
        receipt = verify_ours(server, scheduler=self.scheduler, checker=StopChecker, original_stop=checker)
        self.assertTrue(receipt["idle_rescue"])
        self.server = server

    def add(self, rid, delay=-1, widths=(1,)):
        from vllm import SamplingParams
        from vllm.sequence import Sequence, SequenceGroup

        request_type = 2 if widths != (1,) else 1
        contract = dict(chain_id=rid, domain="lmsys_single", stage_widths=list(widths),
                        stage=0, member=0, deadline_unix_s=time.time() + delay,
                        generation_caps=[8] * len(widths), request_type=request_type)
        info = dict(request_type=request_type, stage_id=0, request_id=0, collection_id=rid,
                    deadline=32, input_len=3, output_len=4, prompt="ok")
        body = dict(ours1=json.dumps(contract), request_info=info,
                    slo_constraint=[.8, .08, 32], sampling_params=dict(max_tokens=8, ignore_eos=True),
                    stream=True, target_output_length=4)
        if request_type == 2:
            body.update(num_stages=1, requests_per_stage=list(widths))
        request_info, _ = self.server._build_request_info(body, 0)
        seq = Sequence(abs(hash(rid)) % 100000, dict(prompt="ok", prompt_token_ids=[1, 2, 3]), 16)
        group = SequenceGroup(rid, [seq], time.time(), request_info,
                              SamplingParams(max_tokens=8, ignore_eos=True))
        self.scheduler.add_seq_group(group)
        return group

    def deliver_expired(self):
        outputs = []
        frontend = SimpleNamespace(engine=SimpleNamespace(scheduler=[self.scheduler], seq_id_to_seq_group={}),
                                   process_request_outputs=outputs.extend)
        self.deliver(frontend, 0)
        return outputs

    def test_rescue_waits_for_idle_and_completion_does_not_mark_chain_failed(self):
        scheduler = self.scheduler
        rescue = self.add("rescue")
        normal = self.add("normal", delay=32)
        scheduler.schedule()
        self.assertEqual([g.request_id for g in scheduler.running], ["normal"])
        self.assertEqual(scheduler._ablation_metrics["rescue_scheduled"], 0)
        scheduler.abort_seq_group("normal")
        scheduler.schedule()
        self.assertEqual([g.request_id for g in scheduler.running], ["rescue"])
        self.assertEqual(scheduler._ablation_metrics["rescue_scheduled"], 1)
        seq = rescue.get_seqs()[0]
        from vllm.sequence import SequenceStatus
        seq.append_token_id(42, {42: SimpleNamespace(logprob=0.0)})
        seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
        scheduler.free_finished_seq_groups()
        self.assertEqual(scheduler._ablation_metrics["rescue_completed"], 1)
        self.assertIsNone(scheduler._rescue)
        self.assertFalse(scheduler.workflow_planner.bindings)
        self.assertFalse(scheduler.workflow_planner.chains)

    def test_normal_arrival_preempts_running_rescue(self):
        scheduler = self.scheduler
        self.add("rescue")
        scheduler.schedule()
        scheduler.schedule()
        self.assertEqual(scheduler._ablation_metrics["rescue_scheduled"], 1)
        self.add("normal", delay=32)
        scheduler.schedule()
        outputs = self.deliver_expired()
        self.assertEqual([o.outputs[0].stop_reason for o in outputs], ["rescue_preempted"])
        self.assertEqual([g.request_id for g in scheduler.running], ["normal"])
        self.assertIsNone(scheduler._rescue)
        self.assertEqual(scheduler._ablation_metrics["rescue_preempted"], 1)

    def test_ttl_and_hidden_cancellation_release_the_slot(self):
        from vllm.sequence import SequenceStatus
        scheduler = self.scheduler
        expired = self.add("rescue")
        scheduler.schedule()
        scheduler._rescue["expires_at"] = 0
        scheduler.schedule()
        self.assertEqual([o.outputs[0].stop_reason for o in self.deliver_expired()], ["rescue_expired"])
        self.assertIsNone(scheduler._rescue)
        self.assertNotIn(expired, scheduler.policy.seq_group_dict.get(expired.collection_id, []))
        self.assertEqual(expired.get_seqs()[0].status, SequenceStatus.FINISHED_ABORTED)
        cancelled = self.add("cancelled")
        self.add("blocker", delay=32)
        scheduler.schedule()
        self.assertIsNotNone(scheduler._rescue)
        scheduler.abort_seq_group("cancelled")
        self.assertIsNone(scheduler._rescue)
        self.assertNotIn(cancelled, scheduler.policy.seq_group_dict.get(cancelled.collection_id, []))
        self.assertNotIn(cancelled.request_id, scheduler.workflow_planner.bindings)
        self.assertEqual(cancelled.get_seqs()[0].status, SequenceStatus.FINISHED_ABORTED)

    def test_only_one_unstarted_singleton_is_retained(self):
        scheduler = self.scheduler
        first = self.add("first")
        second = self.add("second")
        scheduler.schedule()
        self.assertEqual(scheduler._rescue["group"], first)
        self.assertEqual(scheduler._ablation_metrics["rescue_retained"], 1)
        self.assertEqual(scheduler._ablation_metrics["rescue_scheduled"], 1)
        self.assertIn(first.request_id, scheduler.workflow_planner.bindings)
        self.assertNotIn(second.request_id, scheduler.workflow_planner.bindings)
        self.assertEqual([o.outputs[0].stop_reason for o in self.deliver_expired()], ["expired_waiting"])

    def test_cohort_and_previously_dispatched_requests_stay_expired(self):
        scheduler = self.scheduler
        cohort = self.add("cohort", widths=(2,))
        self.assertFalse(cohort.is_finished())
        scheduler.schedule()
        self.assertEqual([o.outputs[0].stop_reason for o in self.deliver_expired()], ["expired_waiting"])
        started = self.add("started", delay=32)
        scheduler._workflow_dispatched.add(started.request_id)
        scheduler.workflow_planner.chains["started"].deadline = 0
        scheduler.schedule()
        self.assertEqual([o.outputs[0].stop_reason for o in self.deliver_expired()], ["expired_running"])
        self.assertIsNone(scheduler._rescue)

    def test_legacy_first_token_deadline_and_ignored_retirement(self):
        from ours1.v1_policy import Member, _Chain
        scheduler = self.scheduler
        group = self.add("latency", delay=32)
        member = Member(chain_id="latency", domain="lmsys_single", widths=(1,), stage=0, member=0,
                        deadline_unix_s=1_000_000_100.0, ttft_slo_s=.8, tbt_slo_s=.08)
        chain = _Chain(member, 200.0)
        chain.stage_arrived_at = 100.0
        group.get_seqs()[0].append_token_id(42, {42: SimpleNamespace(logprob=0.0)})
        for stamp, expected in ((1_000_000_000.9, True), (1_000_000_000.7, False)):
            group.metrics.first_token_time = stamp
            self.assertEqual(scheduler._expired(group, member, chain, 101.0), expected)
        scheduler._on_finished(group)
        self.assertNotIn(group.request_id, scheduler.workflow_planner.bindings)
        self.assertNotIn(group, scheduler.policy.seq_group_dict.get(group.collection_id, []))
        self.assertNotIn("latency", scheduler.workflow_planner.chains)

    def test_native_ignored_result_retires_planner_and_policy(self):
        from ours1.v1_policy import Plan
        from vllm.core.scheduler import AllocStatus
        scheduler = self.scheduler
        group = self.add("ignored", delay=32)
        scheduler.workflow_planner.plan = lambda *args, **kwargs: Plan((group.request_id,))
        scheduler.block_manager.can_allocate = lambda *args, **kwargs: AllocStatus.NEVER
        scheduler.schedule()
        self.assertNotIn(group.request_id, scheduler.workflow_planner.bindings)
        self.assertNotIn(group, scheduler.policy.seq_group_dict.get(group.collection_id, []))
        self.assertFalse(scheduler.running)
        self.assertFalse(scheduler.workflow_planner.chains)

    def test_hidden_rescue_keeps_engine_loop_alive(self):
        import anew_policy_entry_tp as entry
        from jitserve import server

        scheduler = self.scheduler
        repo = Path(server.__file__).resolve().parents[1]
        with patch.object(server.AsyncLLMEngine, "engine_step", new=AsyncMock(return_value=False)):
            with patch.object(entry, "masked_uuids", return_value=("test",)):
                entry.install(repo, Path(os.devnull), "test", "ours")
            frontend = SimpleNamespace(
                engine=SimpleNamespace(scheduler=[scheduler], seq_id_to_seq_group={}),
                process_request_outputs=lambda outputs: None,
            )
            scheduler._rescue = {"group": object()}
            self.assertTrue(asyncio.run(server.AsyncLLMEngine.engine_step(frontend, 0)))
            scheduler._rescue = None
            self.assertFalse(asyncio.run(server.AsyncLLMEngine.engine_step(frontend, 0)))

    def test_natural_completion_of_last_normal_request_releases_rescue(self):
        from vllm.sequence import SequenceStatus
        scheduler = self.scheduler
        self.add("rescue")
        normal = self.add("normal", delay=32)
        scheduler.schedule()
        self.assertEqual([group.request_id for group in scheduler.running], ["normal"])
        normal.get_seqs()[0].status = SequenceStatus.FINISHED_LENGTH_CAPPED
        scheduler.free_finished_seq_groups()
        self.assertFalse(scheduler.running)
        scheduler.schedule()
        self.assertEqual(scheduler._ablation_metrics["rescue_scheduled"], 1)


if __name__ == "__main__":
    unittest.main()
