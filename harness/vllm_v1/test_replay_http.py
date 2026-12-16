import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from first_stage import observations, report_group
from launch_pair import CONFIG_RECEIPT, launch, slot_steps, verify_engine_config, wait_owned_release, wide_bank_enabled
from replay_http import AnewStream, Stream, build_payload, compare, dump, recorded_requests, sha, summarize


class ReplayTest(unittest.TestCase):
    def test_autokv_launch_omits_both_manual_memory_settings(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            for auto in (True, False):
                with self.subTest(auto=auto):
                    dest = out / str(auto)
                    dest.mkdir()
                    args = SimpleNamespace(
                        out=dest, gpu=2, gpu_uuid="test", model="/model", slots=128,
                        memory=None, auto_kv=auto, kv_cache_bytes=None if auto else 1024,
                        preemption=True, smoke=False, preemption_probe=False,
                        wide_bank_ablation=False, single_arm=True, wide_bank=False,
                        reference_programs=None, engine_default_execution=True,
                    )

                    def intercept(argv, **kwargs):
                        self.assertEqual(argv[argv.index("--max-num-seqs") + 1], "128")
                        self.assertNotIn("--enforce-eager", argv)
                        if auto:
                            self.assertNotIn("--kv-cache-memory-bytes", argv)
                            self.assertNotIn("--gpu-memory-utilization", argv)
                        else:
                            self.assertEqual(argv[argv.index("--kv-cache-memory-bytes") + 1], "1024")
                            self.assertEqual(argv[argv.index("--gpu-memory-utilization") + 1], "0.72")
                        raise RuntimeError("stop before GPU")

                    with patch("launch_pair.idle"), patch("launch_pair.subprocess.Popen", side_effect=intercept):
                        with self.assertRaisesRegex(RuntimeError, "stop before GPU"):
                            launch(args, "ours1")

    def test_finished_arm_releases_owned_process_without_requiring_foreign_process_to_exit(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            args = SimpleNamespace(gpu=1, gpu_uuid="test")
            with patch("launch_pair.nv", return_value="test, 120"), \
                    patch("launch_pair.pids", side_effect=[{11}, {22}]), \
                    patch("launch_pair.os.getpgid", side_effect=[100, 200]), \
                    patch("launch_pair.time.sleep") as wait:
                wait_owned_release(args, work, 100)
            wait.assert_called_once()
            row = json.loads((work / "GPU_RELEASE.json").read_text())
            self.assertTrue(row["owned_compute_released"])
            self.assertFalse(row["idle_for_next_arm"])
            self.assertEqual(row["foreign_compute_pids"], [22])

    def test_official_anew_wire_receipts_fragment_and_stop_without_retokenizing(self):
        row = dict(target=2, output_tokens=0, first_token=None, finish_reason=None)
        stream = AnewStream(row)
        make = lambda count, reason: json.dumps({"replay_receipt": {
            "prompt_tokens": 3, "prompt_sha256": "frozen-prompt",
            "output_tokens": count, "reason": reason,
        }}).encode() + b"\0"
        first = make(1, None)
        stream.feed(first[:9], 1.0)
        self.assertIsNone(row["first_token"])
        stream.feed(first[9:] + make(2, "length"), 2.0)
        self.assertTrue(stream.finalize())
        self.assertEqual((row["first_token"], row["prompt_tokens"], row["output_tokens"]), (2, 3, 2))
        self.assertEqual(row["prompt_token_sha256"], "frozen-prompt")

    def test_official_anew_abort_never_scores_a_completed_member(self):
        row = dict(target=2, output_tokens=0, first_token=None, finish_reason=None)
        stream = AnewStream(row)
        stream.feed(json.dumps({"replay_receipt": {
            "prompt_tokens": 3, "prompt_sha256": "frozen-prompt", "output_tokens": 1, "reason": "abort",
        }}).encode() + b"\0", 1.0)
        self.assertFalse(stream.finalize())
        self.assertEqual(row["policy_outcome"], "engine_abort")
        self.assertEqual(row["prompt_tokens"], 3)

    def test_first_stage_wait_uses_last_sibling_and_retains_censored_roots(self):
        a = dict(phase="main", collection_id=1, topology=[3, 1], planned=11, deadline=20,
                 status="COMPLETE", end=18,
                 stages=[[dict(first_token=t) for t in (14, 13, 16)]])
        b = dict(a, collection_id=2, planned=16, deadline=28, status="CENSORED",
                 stages=[[dict(first_token=t) for t in (17, None, 18)]])
        start = dict(origin=10, cutoff=21)
        reference = observations([a, b], start, (3, 1))
        faster = dict(a, stages=[[dict(first_token=t) for t in (12, 13, 14)]])
        result = report_group(reference, observations([faster, b], start, (3, 1)))
        self.assertEqual(result["reference"]["all_first_tokens_observed"], 1)
        self.assertEqual(result["reference"]["restricted_mean_wait_s"], 5)
        self.assertEqual(result["candidate"]["restricted_mean_wait_s"], 4)
        self.assertEqual(result["paired_observed_median_delta_s"], -2)
        self.assertEqual(result["restricted_mean_wait_delta_s"], -1)

    def test_slot_steps_counts_only_banks_and_empty_slots_in_measured_window(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "http").mkdir()
            dump(work / "http" / "START.json", dict(origin=10, cutoff=20))
            (work / "slot-steps.log").write_text("9 2 2\n10 2 1\n12 0 3\n19 1 0\n20 2 2\n")
            self.assertEqual(slot_steps(work), dict(
                model_steps=3, bank_model_steps=2, reserved_slot_steps=3,
                empty_slot_steps=4, reserved_and_empty_slot_steps=1,
            ))

    def test_engine_config_rejects_missing_wrong_mode_and_foreign_process(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            config = dict(ablation="no_preemption", proactive_preemption=False, wide_bank=False,
                          program_sha256={"v1_scheduler.py": "scheduler"})
            path = work / CONFIG_RECEIPT
            with self.assertRaisesRegex(ValueError, "missing engine"):
                verify_engine_config(work, config, "fit")
            event = dict(schema=1, pid=123, ablation="full", proactive_preemption=False, wide_bank=False,
                         fit_sha256="fit", scheduler_sha256="scheduler")
            dump(path, event)
            with self.assertRaisesRegex(ValueError, "does not match"):
                verify_engine_config(work, config, "fit")
            event["ablation"] = "no_preemption"
            dump(path, event)
            with patch("launch_pair.os.getpgid", return_value=999):
                with self.assertRaisesRegex(ValueError, "not from this server"):
                    verify_engine_config(work, config, "fit", server_pid=456)
            with patch("launch_pair.os.getpgid", return_value=456):
                self.assertEqual(verify_engine_config(work, config, "fit", server_pid=456),
                                 dict(effective=event, sha256=sha(path.read_bytes())))

    def stream(self, target=2):
        return Stream(dict(target=target, output_tokens=0, finish_reason=None))

    def test_wide_bank_launcher_default_opt_in_and_ablation(self):
        args = SimpleNamespace(wide_bank=False, wide_bank_ablation=False)
        self.assertFalse(wide_bank_enabled(args, "ours1"))
        self.assertFalse(wide_bank_enabled(args, "reference"))
        args.wide_bank = True
        self.assertTrue(wide_bank_enabled(args, "ours1"))
        self.assertTrue(wide_bank_enabled(args, "reference"))
        self.assertFalse(wide_bank_enabled(args, "native"))
        args.wide_bank, args.wide_bank_ablation = False, True
        self.assertFalse(wide_bank_enabled(args, "wide_off"))
        self.assertTrue(wide_bank_enabled(args, "ours1"))

    def test_long_run_path_uses_short_private_ipc_and_cleans_up_on_launch_failure(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / ("long-run-" * 12)
            out.mkdir()
            args = SimpleNamespace(
                out=out, gpu=2, gpu_uuid="test", model="/model", slots=32, memory=0.72,
                preemption=False, smoke=False, preemption_probe=False, wide_bank_ablation=False,
                single_arm=False, wide_bank=False,
                kv_cache_bytes=100, reference_programs=None,
            )
            short_paths = []

            def stop_before_gpu(argv, *, env, **kwargs):
                tmp = Path(env["TMPDIR"])
                short_paths.append(tmp)
                self.assertEqual(tmp, Path(env["VLLM_RPC_BASE_PATH"]))
                self.assertEqual(tmp.parent, Path("/tmp"))
                self.assertTrue(tmp.is_dir())
                self.assertLessEqual(len(str(tmp).encode()) + 37, 107)
                self.assertGreater(len(str(out / "cache/tmp").encode()) + 37, 107)
                (tmp / "mock.sock").touch()
                raise RuntimeError("stop before GPU")

            with patch("launch_pair.idle"), patch("launch_pair.subprocess.Popen", side_effect=stop_before_gpu):
                with self.assertRaisesRegex(RuntimeError, "stop before GPU"):
                    launch(args, "ours1")
            self.assertEqual(len(short_paths), 1)
            self.assertFalse(short_paths[0].exists())

    def event(self, stream, **fields):
        stream.feed(b"data: " + json.dumps(fields).encode(), 1.0)

    def test_complete_exact_stream(self):
        stream = self.stream()
        self.event(stream, choices=[dict(index=0, prompt_token_ids=[1, 2], token_ids=[4])])
        self.event(stream, choices=[dict(index=0, token_ids=[5], finish_reason="length")])
        self.event(stream, choices=[], usage=dict(prompt_tokens=2, completion_tokens=2))
        stream.feed(b"data: [DONE]", 2.0)
        stream.finalize()
        self.assertEqual(stream.row["prompt_tokens"], 2)
        self.assertEqual(stream.row["output_tokens"], 2)

    def test_partial_and_overshoot_never_pass(self):
        stream = self.stream()
        self.event(stream, choices=[dict(index=0, prompt_token_ids=[1], token_ids=[4])])
        with self.assertRaisesRegex(ValueError, "terminal"):
            stream.finalize()
        with self.assertRaisesRegex(ValueError, "overshot"):
            self.event(stream, choices=[dict(index=0, token_ids=[5, 6], finish_reason="length")])

    def test_target_is_not_public_cap(self):
        stages = [[dict(prompt="a", generation_cap=32, output_tokens=9)],
                  [dict(prompt="b", generation_cap=128, output_tokens=11)]]
        p = build_payload("model", "chain", stages, "bbh", 0, 0, 1800000000)
        self.assertEqual(p["max_tokens"], 32)
        self.assertTrue(p["ignore_eos"])
        self.assertEqual(p["vllm_xargs"]["ours1_replay_target"], 9)
        self.assertEqual(json.loads(p["vllm_xargs"]["ours1"])["generation_caps"], [32, 128])

    def test_pair_rejects_mutated_timing_or_req_receipt(self):
        with TemporaryDirectory() as directory:
            arms = [Path(directory) / name for name in ("a", "b")]
            manifest = dict(window_seconds=30, smoke=False, roots=[1, 2], warmup_roots=[])
            req = dict(member=0, prompt_tokens=4, output_tokens=2, cap=8, target=2,
                       prompt_sha256="prompt", prompt_token_sha256="ids",
                       start=2, first_token=3, end=14, finish_reason="length")
            partial = dict(req, output_tokens=1, start=20, first_token=21, end=None,
                           finish_reason=None, prompt_tokens=None, prompt_token_sha256=None)
            raw = [dict(phase="main", collection_id=1, task_id="fixed", topology=[1],
                        domain="bbh", status="COMPLETE", start=1, end=15, deadline=25, stages=[[req]]),
                   dict(phase="main", collection_id=2, task_id="censored", topology=[1],
                        domain="bbh", status="CENSORED", start=19, end=30, deadline=40, stages=[[partial]])]

            def write(root):
                dump(root / "START.json", dict(manifest, origin=0, cutoff=30))
                dump(root / "ROOTS.json", raw)
                result = summarize(manifest, raw, 30)
                result.update(roots_sha256=sha((root / "ROOTS.json").read_bytes()),
                              start_sha256=sha((root / "START.json").read_bytes()))
                dump(root / "RESULT.json", result)

            for root in arms:
                root.mkdir()
                write(root)
            self.assertEqual(compare(*arms)["same_prompt_receipts"], 1)
            self.assertEqual(compare(*arms)["same_attempted_inputs"], 2)
            dump(arms[1] / "START.json", {"cutoff": 31})
            with self.assertRaisesRegex(ValueError, "changed replay trace"):
                compare(*arms)
            partial["target"] = 3
            write(arms[1])
            with self.assertRaisesRegex(ValueError, "attempted inputs differ"):
                compare(*arms)

    def test_barrier_audit_rejects_successor_before_siblings_finish(self):
        first = dict(member=0, start=3, first_token=4, end=9,
                     prompt_sha256="prompt", prompt_token_sha256="ids", prompt_tokens=4,
                     cap=8, target=2, output_tokens=2, finish_reason="length")
        second = dict(first, start=8, first_token=10, end=11)
        root = dict(phase="main", collection_id=1, task_id="fixed", topology=[1, 1],
                    status="COMPLETE", start=2, end=11, stages=[[first], [second]])
        with self.assertRaisesRegex(ValueError, "stage barrier"):
            recorded_requests([root], dict(origin=0, cutoff=30, warmup_roots=[]))
