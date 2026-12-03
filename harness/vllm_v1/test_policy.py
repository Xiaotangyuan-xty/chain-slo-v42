import json
from collections import Counter
from pathlib import Path
import unittest

from ours1.chain_forecast import StageForecaster
from ours1.v1_policy import Member, RequestView, WorkflowPlanner


NOW = 50.0
WALL = 1_800_000_000.0


def member(chain, *, stage=0, index=0, widths=(1, 2, 1), domain="bbh", deadline=120.0):
    return Member.parse(json.dumps(dict(
        chain_id=chain, domain=domain, stage_widths=widths, stage=stage,
        member=index, deadline_unix_s=WALL + deadline,
    )))


def view(rid, *, prompt=32, generated=0, computed=0, cap=40):
    return RequestView(rid, prompt, generated, computed, cap, NOW)


class MockForecaster:
    calls = 0
    prefill_unit = 256

    def __init__(self):
        self.stats = Counter()

    def estimate(self, meta, stage, views, slack, token_seconds):
        self.calls += 1
        self.stats["estimate_calls"] += 1
        self.last = meta, stage, views, slack
        score = sum(v["prompt"] for v in views) / len(views)
        return dict(probability=1.0, score=score, slack_seconds=slack,
                    current_remaining_tokens=64, remaining_work=100,
                    expected_credited_tokens=100 * score, supported=True)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.forecaster = MockForecaster()
        self.planner = WorkflowPlanner(self.forecaster)

    def bind(self, rid, m):
        self.planner.register(rid, m, now=NOW, wall_now=WALL)

    def plan(self, waits, running=(), *, slots=3, free=50, now=NOW, reuse_standby=False):
        return self.planner.plan(
            waits, running, slots=slots, free_blocks=free, block_size=16,
            now=now, token_seconds=0.05, reuse_standby=reuse_standby,
        )

    def finish(self, rid, success=True):
        self.planner.finish(rid, succeeded=success, prompt=32, generated=12)

    def test_partial_then_whole_cohort_and_slot_limit(self):
        self.bind("a", member("c", widths=(2,)))
        self.assertEqual(self.plan([view("a")]).visible, ())
        self.bind("b", member("c", index=1, widths=(2,)))
        waits = [view("a"), view("b")]
        self.assertEqual(self.plan(waits, [view("running")], slots=1).visible, ())
        self.assertEqual(self.plan(waits).visible, ("a", "b"))
        self.assertEqual(self.plan([view("b")], [view("a")], slots=1).visible, ("b",))

    def test_observe_only_native_completion_and_keep_barrier(self):
        self.bind("a", member("c"))
        with self.assertRaisesRegex(ValueError, "previous stage"):
            self.bind("b", member("c", stage=1))
        self.finish("a")
        self.bind("b", member("c", stage=1))
        self.bind("c", member("c", stage=1, index=1))
        self.plan([view("b"), view("c")])
        self.assertEqual(self.forecaster.last[0]["observed"],
                         {0: {0: {"declared_input": 32, "output": 12}}})
        self.finish("b")
        self.assertEqual(self.plan([view("c")]).visible, ("c",))
        with self.assertRaisesRegex(ValueError, "previous stage"):
            self.bind("d", member("c", stage=2))
        self.finish("c")
        self.bind("d", member("c", stage=2))
        self.finish("d")
        self.assertFalse(self.planner.chains)
        self.assertFalse(self.planner.bindings)

    def test_expiry_and_abort_restore_native_best_effort(self):
        self.bind("a", member("c", widths=(2,), deadline=2))
        self.assertEqual(self.plan([view("a")]).refresh_at, NOW + 2)
        self.assertEqual(self.plan([view("a")], now=NOW + 2).visible, ("a",))
        self.bind("b", member("d", widths=(2,)))
        self.bind("c", member("d", widths=(2,), index=1))
        self.finish("b", False)
        self.assertEqual(self.plan([view("c")]).visible, ("c",))
        self.finish("c", False)
        self.assertNotIn("d", self.planner.chains)

    def test_ordering_preserves_ordinary_and_ranks_waiting_chains(self):
        self.bind("a", member("a", widths=(1,)))
        self.bind("b", member("b", widths=(1,)))
        plan = self.plan([view("a"), view("plain"), view("b", prompt=40)], slots=3)
        self.assertEqual(plan.visible, ("plain", "b", "a"))
        self.assertEqual(self.plan([view("a"), view("plain")], slots=1).visible,
                         ("plain",))

    def test_invalid_contract(self):
        self.bind("a", member("c", widths=(2,)))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.bind("b", member("c", widths=(2,), index=1, deadline=121))
        with self.assertRaisesRegex(ValueError, "duplicate member"):
            self.bind("b", member("c", widths=(2,)))
        with self.assertRaises(ValueError):
            Member.parse('{"deadline_unix_s":NaN}')

    def test_real_frozen_fit_ranks_complete_cohort(self):
        path = Path(__file__).resolve().parents[2] / "assets" / "OURS1_FIT_MODEL.json"
        self.planner = WorkflowPlanner(StageForecaster.load(path))
        self.bind("a", member("fit", widths=(1, 3, 1), deadline=200))
        waits = [view("a", prompt=128, cap=384)]
        self.assertEqual(self.plan(waits).visible, ("a",))
        self.assertGreater(self.planner.forecaster.stats["estimate_calls"], 0)

    def test_future_stage_caps_do_not_share_one_global_maximum(self):
        fit = StageForecaster()
        row = {"id": "test-donor", "stages": [
            {"inputs": [8], "outputs": [200]},
            {"inputs": [8], "outputs": [200]},
            {"inputs": [8], "outputs": [200]},
        ]}
        budgeted = fit.future_components(row, 0, (1, 1, 1), 1024, (200, 7, 13))
        unbudgeted = fit.future_components(row, 0, (1, 1, 1), 1024, (200, 200, 200))
        self.assertAlmostEqual(unbudgeted[0] - budgeted[0], 380)
        self.assertAlmostEqual(unbudgeted[1] - budgeted[1], 380)
        self.assertAlmostEqual(unbudgeted[2] - budgeted[2], 8 * 380)

    def test_stage_handoff_reserves_then_fast_tracks_whole_cohort(self):
        self.bind("a", member("a", widths=(1, 2)))
        self.bind("b", member("b", widths=(1,)))
        plan = self.plan([view("a", prompt=40), view("b")], slots=1)
        self.planner.record_dispatch("a", plan.admitted_scores["a"])
        self.planner.finish("a", succeeded=True, prompt=40, generated=8, now=NOW)
        held = self.plan([view("b")], slots=1)
        self.assertEqual(held.visible, ())
        self.assertEqual(held.handoff_reserved, 1)
        self.assertAlmostEqual(held.refresh_at, NOW + 0.12)
        self.bind("a1", member("a", widths=(1, 2), stage=1))
        partial = self.plan([view("b"), view("a1")], slots=2, now=NOW + 0.01)
        self.assertNotIn("a1", partial.visible)
        self.bind("a2", member("a", widths=(1, 2), stage=1, index=1))
        full = self.plan([view("b"), view("a1"), view("a2")], slots=2, now=NOW + 0.02)
        self.assertEqual(full.visible, ("a1", "a2"))
        self.assertEqual(full.fast_track, ("a1", "a2"))

    def test_handoff_expires_and_refill_reuses_forecast(self):
        self.bind("a", member("a", widths=(1, 2)))
        self.bind("b", member("b", widths=(1,)))
        first = self.plan([view("a", prompt=36), view("b")], slots=1)
        self.assertEqual(first.visible, ("a",))
        self.planner.record_dispatch("a", first.admitted_scores["a"])
        self.planner.finish("a", succeeded=True, prompt=36, generated=8, now=NOW)
        previous_calls = self.forecaster.calls
        after = self.plan([view("b")], slots=1, now=NOW + 0.13, reuse_standby=True)
        self.assertEqual(after.visible, ("b",))
        self.assertEqual(after.standby_refill, ("b",))
        self.assertEqual(after.handoff_reserved, 0)
        self.assertEqual(self.forecaster.calls, previous_calls)

    def test_recompute_displacement_requires_whole_beneficial_replacement(self):
        for rid in ("r1", "r2"):
            self.bind(rid, member(rid, widths=(1,)))
        self.bind("a", member("wait", widths=(2,)))
        running = [view("r1"), view("r2")]
        args = dict(native_blocks={"r1": 2, "r2": 2}, free_blocks=100, block_size=16,
                    now=NOW, token_seconds=0.05)
        self.assertIsNone(self.planner.propose_displacement([view("a")], running, **args))
        self.bind("b", member("wait", widths=(2,), index=1))
        self.assertIsNone(self.planner.propose_displacement([view("a"), view("b")], running, **args))
        move = self.planner.propose_displacement(
            [view("a", prompt=200), view("b", prompt=200)], running, **args,
        )
        self.assertEqual(set(move.victims), {"r1", "r2"})
        self.assertEqual(set(move.replacement), {"a", "b"})
        self.assertGreater(move.effective_score, move.victim_floor)


if __name__ == "__main__":
    unittest.main()
