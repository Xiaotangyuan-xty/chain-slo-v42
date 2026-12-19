"""CPU-only ablation binding checks for the JITServe artifact venv."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("OURS_ARTIFACT_FIT"), "needs JITServe artifact and mixed FIT bank")
class AblationTests(unittest.TestCase):
    def test_bindings(self):
        import anew_policy_entry_tp as entry
        from jitserve import server
        from vllm.config import CacheConfig, SchedulerConfig
        from vllm.engine import llm_engine
        from vllm.engine.output_processor.stop_checker import StopChecker
        from ours_jitserve import ArtifactChainScheduler, verify_ours

        repo = Path(server.__file__).resolve().parents[1]
        checker = StopChecker.maybe_stop_sequence
        for obj, keys in [
            (server, ("engine", "_build_sampling_params", "_build_request_info", "_is_dropped", "_refine_online", "json", "init_app")),
            (server.AsyncLLMEngine, ("engine_step", "from_engine_args")),
            (llm_engine.LLMEngine, ("__init__",)),
            (ArtifactChainScheduler, (
                "_init_model_config", "_init_fit_path", "_init_ablation", "_init_v3",
                "_init_kv_knee_cap_ratio", "_init_planner_ablation",
                "_init_expiry_mode", "_init_native_visibility", "_init_fast_track",
            )),
        ]:
            for key in keys:
                self.addCleanup(setattr, obj, key, vars(obj).get(key, getattr(obj, key)))
        with patch.object(entry, "masked_uuids", return_value=("test",)):
            entry.install(repo, Path(os.devnull), "test", "ours")

        hf = SimpleNamespace(
            num_hidden_layers=32, hidden_size=4096, num_attention_heads=32,
            intermediate_size=14336, num_key_value_heads=8, vocab_size=128256,
        )
        cases = [
            ("myopic_stage", "both", "planner", "a", "full", True, True, 7658, False),
            ("no_future_credit", "both", "planner", "a", "full", True, True, 7658, False),
            ("full", "waiting_only", "planner", "a", "full", True, True, 7658, False),
            ("full", "both", "all", "a", "full", True, True, 7658, False),
            ("full", "both", "planner", "off", "plus_ac", False, False, 7658, False),
            ("full", "both", "planner", "a", "plus_ab", True, True, None, False),
            ("full", "both", "planner", "a", "full", True, True, 7658, True),
        ]
        from ours1.decode_clock import HorizonClock

        tests = [("", case) for case in cases]
        frozen = ("full", "both", "planner", "a", "full", True, True, 7658, False)
        tests.extend((features, frozen) for features in ("A", "B", "C", "AB", "AC", "BC", "ABC", "D", "BD", "CD", "BCD", "E", "BE", "DE", "BDE"))
        for features, case in tests:
            planner, expiry, visibility, v3, kv, adaptive, bw, cap, fast_track = case
            with self.subTest(planner=planner, expiry=expiry, visibility=visibility, v3=v3, kv=kv, fast_track=fast_track):
                env = {
                    "OURS_POLICY_FLAGS": features,
                    "OURS_ARTIFACT_PLANNER": planner,
                    "OURS_ARTIFACT_EXPIRY": expiry,
                    "OURS_ARTIFACT_VISIBILITY": visibility,
                    "OURS_ARTIFACT_V3": v3,
                    "OURS_ARTIFACT_KV_ABLATION": kv,
                    "OURS_ARTIFACT_KV_CAP_RATIO": "1.0",
                    "OURS_ARTIFACT_FAST_TRACK": "1" if fast_track else "0",
                }
                with patch.dict(os.environ, env, clear=False):
                    ArtifactChainScheduler._init_model_config = SimpleNamespace(
                        dtype=SimpleNamespace(itemsize=2), hf_config=hf,
                    )
                    ArtifactChainScheduler._init_ablation = kv
                    ArtifactChainScheduler._init_v3 = {"mode": v3}
                    ArtifactChainScheduler._init_kv_knee_cap_ratio = 1.0
                    ArtifactChainScheduler._init_planner_ablation = planner
                    ArtifactChainScheduler._init_expiry_mode = expiry
                    ArtifactChainScheduler._init_native_visibility = visibility
                    ArtifactChainScheduler._init_fast_track = fast_track
                    cache = CacheConfig(
                        block_size=16, gpu_memory_utilization=.9, swap_space=8,
                        cache_dtype="auto", is_attention_free=False,
                    )
                    cache.num_gpu_blocks, cache.num_cpu_blocks = 28214, 4096
                    config = SchedulerConfig("generate", 512, 128, 8192, enable_chunked_prefill=True)
                    scheduler = ArtifactChainScheduler(config, cache, None)
                    receipt = verify_ours(server, scheduler, StopChecker, checker)
                    self.assertEqual(receipt["policy_flags"], features)
                    self.assertEqual(scheduler.workflow_planner.spare_fill, "A" in features)
                    self.assertEqual(isinstance(scheduler._workflow_decode_clock, HorizonClock), "B" in features)
                    self.assertEqual(scheduler.tail_control, "C" in features)
                    self.assertEqual(scheduler.workflow_planner.risk_gate, "E" in features)
                    self.assertEqual(receipt["planner_ablation"], planner)
                    self.assertEqual(receipt["expiry_mode"], expiry)
                    self.assertEqual(receipt["native_visibility"], visibility)
                    self.assertEqual(receipt["v3"]["mode"], v3)
                    self.assertEqual(receipt["kv_bw_work_enabled"], bw)
                    self.assertEqual(receipt["stage0_kv_cap_blocks"], cap)
                    self.assertEqual(receipt["fast_track"], fast_track)
                    self.assertEqual(scheduler.workflow_planner.forecaster.adaptive_throughput, adaptive)
                    myopic = planner == "myopic_stage"
                    self.assertEqual(receipt["include_future_work"], planner != "no_future_work" and not myopic)
                    self.assertEqual(receipt["include_future_critical"], planner != "no_future_critical" and not myopic)
                    self.assertEqual(receipt["include_future_credit"], planner != "no_future_credit" and not myopic)


if __name__ == "__main__":
    unittest.main()
