import unittest
from pathlib import Path

import formal_six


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


if __name__ == "__main__":
    unittest.main()
