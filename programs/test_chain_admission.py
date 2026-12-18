import unittest
from types import SimpleNamespace

from ours1.chain_admission import select
from ours1.v1_policy import Member, RequestView, WorkflowPlanner


def zero_probability_goal(*, stage=0, member_count=1, prompt=100):
    return {
        "chain": "chain",
        "stage": stage,
        "deadline": 100.0,
        "arrival": 0.0,
        "probability": 0.0,
        "remaining_work": 1.0,
        "score": 0.0,
        "critical_min_seconds": 1.0,
        "slack_seconds": 10.0,
        "supported": True,
        "expired": False,
        "members": [
            {
                "request": f"request-{index}",
                "prompt": prompt,
                "generated": 0,
                "max_tokens": 100,
                "arrival": float(index),
            }
            for index in range(member_count)
        ],
    }


class ChainAdmissionTests(unittest.TestCase):
    def test_zero_probability_stage0_fallback_respects_kv_knee_cap(self):
        for use_cohort in (True, False):
            with self.subTest(use_cohort=use_cohort):
                selected, rows = select(
                    [zero_probability_goal()],
                    capacity=100,
                    max_seqs=1,
                    block_size=16,
                    stage0_capacity=1,
                    use_cohort=use_cohort,
                )

                self.assertEqual(selected, set())
                self.assertEqual(rows[0]["admit_tier"], "rejected")

    def test_zero_probability_stage1_fallback_can_use_physical_capacity(self):
        selected, rows = select(
            [zero_probability_goal(stage=1)],
            capacity=100,
            max_seqs=1,
            block_size=16,
            stage0_capacity=1,
        )

        self.assertEqual(selected, {"request-0"})
        self.assertEqual(rows[0]["admit_tier"], "best_effort_single")

    def test_zero_probability_stage0_fallback_does_not_split_a_cohort(self):
        selected, rows = select(
            [zero_probability_goal(member_count=2, prompt=50)],
            capacity=100,
            max_seqs=2,
            block_size=16,
            stage0_capacity=5,
        )

        self.assertEqual(selected, set())
        self.assertEqual(rows[0]["admit_tier"], "rejected")

    def test_idle_fallback_respects_physical_kv_capacity(self):
        planner = WorkflowPlanner(SimpleNamespace())
        planner.register(
            "request",
            Member(
                chain_id="chain",
                domain="test",
                widths=(1,),
                stage=0,
                member=0,
                deadline_unix_s=100.0,
                generation_caps=(100,),
                request_type=1,
            ),
            now=0.0,
            wall_now=0.0,
        )
        view = RequestView(
            "request", prompt=100, generated=0, computed=0,
            max_tokens=100, arrival=0.0,
        )

        plan = planner.plan(
            [view], [], slots=1, free_blocks=1, block_size=16,
            now=0.0, token_seconds=0.05, allow_fit=False,
            stage0_free_blocks=1,
        )

        self.assertEqual(plan.visible, ())


if __name__ == "__main__":
    unittest.main()
