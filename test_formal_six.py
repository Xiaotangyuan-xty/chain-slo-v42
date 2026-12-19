import fcntl
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from pathlib import Path

import formal_six
from harness import six_resources
from harness.six_audit import cross_audit, native_receipts


class FormalSixTests(unittest.TestCase):
    def test_primary_arm_order_is_frozen(self):
        self.assertEqual(
            formal_six.PRIMARY_ARMS,
            ("ours", "jitserve", "vllm", "sarathi", "ltr", "autellix"),
        )

    def test_command_matrix_has_smoke_and_context_contracts(self):
        for model, (tp, context) in formal_six.MODELS.items():
            for arm in formal_six.PRIMARY_ARMS:
                with self.subTest(model=model, arm=arm):
                    command = formal_six.build_command(
                        arm, model=model, rate=6, out=Path("/tmp/six"),
                        gpus=[f"GPU-{index}" for index in range(tp)],
                        tp=tp, context=context, window=180, smoke=True,
                    )
                    self.assertIn("--smoke", command)
                    self.assertIn("--window", command)
                    self.assertIn(str(context), command)


    def test_rotation_is_balanced_for_the_matrix(self):
        orders = [formal_six.arm_order(m, r) for m in formal_six.MODELS for r in (6, 8)]
        for order in orders:
            self.assertCountEqual(order, formal_six.PRIMARY_ARMS)
        for slot in zip(*orders):
            self.assertEqual(set(slot), set(formal_six.PRIMARY_ARMS))
            self.assertLessEqual(max(slot.count(a) for a in slot), 2)

    def test_slurm_dry_run(self):
        script = Path(__file__).with_name("formal_six.sbatch")
        for model, (tp, _) in formal_six.MODELS.items():
            cmd = subprocess.check_output(["bash", script, "--dry-run", model, "6", "formal"], text=True)
            self.assertIn(f"--gres=gpu:a800:{tp}", cmd)
            self.assertIn(f"--cpus-per-task={ {1:16, 2:32, 4:128}[tp] } ", cmd)
            self.assertIn(f"--mem={ {1:32, 2:64, 4:256}[tp] }G ", cmd)

    def test_core_leases_exclude_smt_siblings_and_release_on_failure(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with six_resources.lease_cores(directory, {(0, 1): 4}, 1) as first:
                with six_resources.lease_cores(directory, {(0, 1): 68, (1, 1): 74}, 1) as other:
                    self.assertEqual(first, [4])
                    self.assertEqual(other, [74])
                with patch.object(six_resources.time, "sleep", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        with six_resources.lease_cores(directory, {(0, 1): 68}, 1):
                            self.fail("double lease")
            with six_resources.lease_cores(directory, {(0, 1): 68}, 1) as free:
                self.assertEqual(free, [68])

    def test_qrf_methods_share_one_lock(self):
        with TemporaryDirectory() as tmp, patch.object(six_resources, "lock_directory", return_value=Path(tmp)):
            for arm in formal_six.PRIMARY_ARMS:
                with six_resources.predictor_lock(arm), (Path(tmp) / "qrf").open("a") as check:
                    if arm in ("jitserve", "ltr"):
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    else:
                        fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_receipt_pairs_include_successors_missing_from_ours(self):
        arms = {a: ({1: "task"}, {1: "tokens"}, {1: "tokens"}) for a in formal_six.PRIMARY_ARMS}
        arms["ltr"][1][2] = "partial"
        self.assertEqual(len(cross_audit(arms)), 15)
        for index in range(3):
            with self.subTest(index=index):
                arms["ltr"][index][2] = "first"
                arms["autellix"][index][2] = "second"
                with self.assertRaisesRegex(ValueError, "ltr/autellix"):
                    cross_audit(arms)
                del arms["autellix"][index][2]

    def test_exact_stop_frozen_targets_and_partial_receipts(self):
        job = dict(domain="single", task_id="x", stage_widths=[1], request_type=1,
                   received_slo=[.8, .08, 8], arrival_offset_seconds=1.)
        entry = dict(prompt_sha256="input", generation_cap=1056, output_tokens=1025)
        req = dict(start=11., first_token=12., end=15., prompt_sha256="input", cap=1056,
                   prompt_token_sha256="hash", prompt_tokens=10, input_token_count=10,
                   target=1025, native_target=1025, native_cap=1056, output_tokens=1025, finish_reason="stop")
        root = dict(job, collection_id=1, phase="main", topology=[1], planned=11., deadline=19.,
                    stages=[[req]])

        def check():
            return native_receipts([root], {"origin": 10.}, {("main", 1): (job, [[entry]])})

        self.assertEqual(check()[("main", 1, 0, 0)], (10, "hash"))
        for key, value in [("target", 1024), ("native_target", 1024), ("native_cap", 1024),
                           ("output_tokens", 1024), ("finish_reason", "length"), ("prompt_sha256", "other")]:
            with self.subTest(key=key), patch.dict(req, {key: value}), self.assertRaises(ValueError):
                check()
        with patch.dict(root, {"planned": 11.5}), self.assertRaises(ValueError):
            check()
        req.update(end=None, finish_reason=None, output_tokens=6)
        self.assertTrue(check())
        req.update(finish_reason="abort", policy_outcome="expired_waiting", first_token=None,
                   prompt_tokens=0, output_tokens=0)
        self.assertTrue(check())
        req.update(policy_outcome="engine_abort")
        with self.assertRaises(ValueError):
            check()


if __name__ == "__main__":
    unittest.main()
