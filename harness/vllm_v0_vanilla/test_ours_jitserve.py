"""CPU-only integration check, run in the JITServe artifact venv with programs on PYTHONPATH."""
import asyncio
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("OURS_ARTIFACT_FIT"), "needs JITServe artifact and mixed FIT bank")
class ArtifactTests(unittest.TestCase):
    def test_scheduler_and_generate(self):
        import anew_policy_entry_tp as entry
        from jitserve import server
        from vllm.config import CacheConfig, SchedulerConfig
        from vllm.engine import llm_engine
        from vllm.engine.output_processor.stop_checker import StopChecker
        from vllm.sequence import Sequence, SequenceGroup
        from ours_jitserve import ArtifactChainScheduler, deliver_expired, verify_ours

        repo = Path(server.__file__).resolve().parents[1]
        checker = StopChecker.maybe_stop_sequence
        for obj, keys in [(server, ("engine", "_build_sampling_params", "_build_request_info", "_is_dropped", "_refine_online",
                                    "json", "init_app")),
                          (server.AsyncLLMEngine, ("engine_step", "from_engine_args")),
                          (llm_engine.LLMEngine, ("__init__",)),
                          (ArtifactChainScheduler, ("_init_model_config", "_init_fit_path"))]:
            for key in keys:
                self.addCleanup(setattr, obj, key, vars(obj).get(key, getattr(obj, key)))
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
        scheduler = ArtifactChainScheduler(config, cache, None)
        receipt = verify_ours(server, scheduler, StopChecker, checker)
        self.assertEqual(receipt["stage0_kv_cap_blocks"], 7658)

        def body(i, delay):
            contract = dict(chain_id=str(i), domain="lmsys_single", stage_widths=[1],
                            stage=0, member=0, deadline_unix_s=time.time() + delay,
                            generation_caps=[1056], request_type=1)
            info = dict(request_type=1, stage_id=0, request_id=0, collection_id=i,
                        deadline=32, input_len=3, output_len=1025, prompt="ok")
            return dict(ours1=json.dumps(contract), request_info=info, slo_constraint=[.8, .08, 32],
                        sampling_params=dict(max_tokens=1056, ignore_eos=True),
                        stream=True, target_output_length=1025)

        for i, delay in [(1, -1), (2, 32)]:
            data = body(i, delay)
            params = server._build_sampling_params(data)
            info, _ = server._build_request_info(data, 0)
            seq = Sequence(i, dict(prompt="ok", prompt_token_ids=[1, 2, 3]), 16)
            group = SequenceGroup(str(i), [seq], time.time(), info, params)
            self.assertEqual(seq.real_output_len, server.DEFAULT_PREDICTION_LENGTH)
            self.assertEqual(info.output_len, server.DEFAULT_PREDICTION_LENGTH)
            scheduler.add_seq_group(group)

        outputs = []
        engine = SimpleNamespace(scheduler=[scheduler], seq_id_to_seq_group={})
        frontend = SimpleNamespace(engine=engine, process_request_outputs=outputs.extend)
        scheduler.schedule()
        deliver_expired(frontend, 0)
        self.assertEqual([g.request_id for g in scheduler.running], ["2"])
        scheduler.workflow_planner.chains["2"].deadline = 0
        scheduler.schedule()
        deliver_expired(frontend, 0)
        self.assertEqual([o.outputs[0].stop_reason for o in outputs],
                         ["expired_waiting", "expired_running"])
        self.assertFalse(scheduler.policy.seq_group_dict or scheduler.workflow_planner.bindings)
        self.assertEqual(scheduler.block_manager.get_num_free_gpu_blocks(), cache.num_gpu_blocks)

        async def generate(*args, **kwargs):
            yield outputs[0]

        async def request_body():
            return body(3, 32)

        async def connected():
            return False

        async def check_wire():
            server.engine = SimpleNamespace(generate=generate)
            response = await server.generate(SimpleNamespace(json=request_body, is_disconnected=connected))
            self.assertEqual(response.status_code, 200)
            chunks = [chunk async for chunk in response.body_iterator]
            receipt = json.loads(b"".join(chunks).rstrip(b"\0"))["replay_receipt"]
            self.assertEqual(receipt["policy_outcome"], "expired_waiting")
            self.assertEqual(receipt["computed_prompt_tokens"], 0)

        asyncio.run(check_wire())


if __name__ == "__main__":
    unittest.main()
