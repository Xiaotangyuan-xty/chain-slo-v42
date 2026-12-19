import json
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import unittest

from ours1.chain_forecast import StageForecaster
from ours1.v1_policy import Admission, Member, RequestView, WorkflowPlanner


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
    def test_forecast_charges_recompute_beyond_the_prompt_until_decode_ready(self):
        def pending(generated, computed):
            r = view("req", prompt=32, generated=generated, computed=computed)
            return r.forecast_view(0, 40)["prefill_tokens"]

        self.assertEqual(pending(0, 0), 32)
        self.assertEqual(pending(9, 16), 24)
        self.assertEqual(pending(9, 32), 8)
        self.assertEqual(pending(9, 36), 4)
        self.assertEqual(pending(9, 40), 0)

    def setUp(self):
        self.forecaster = MockForecaster()
        self.planner = WorkflowPlanner(self.forecaster)

    def bind(self, rid, m):
        self.planner.register(rid, m, now=NOW, wall_now=WALL)

    def plan(self, waits, running=(), *, slots=3, free=50, now=NOW, reuse_standby=False, allow_fit=True):
        return self.planner.plan(
            waits, running, slots=slots, free_blocks=free, block_size=16,
            now=now, token_seconds=0.05, reuse_standby=reuse_standby, allow_fit=allow_fit,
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

    def test_ablate_cohort_packing_without_bypassing_submission_or_logical_kv(self):
        self.planner = WorkflowPlanner(self.forecaster, ablation="no_cohort_packing")
        self.bind("a", member("c", widths=(2,)))
        running = [view("plain")]
        self.assertFalse(self.plan([view("a")], running, slots=1).visible)
        self.bind("b", member("c", index=1, widths=(2,)))
        waits = [view("a"), view("b")]
        self.assertFalse(self.plan(waits, running, slots=1, free=4).visible)
        plan = self.plan(waits, running, slots=1, free=5)
        self.assertEqual(plan.visible, ("a",))
        self.assertEqual(plan.admissions[0].blocks, 5)
        self.assertEqual(self.plan([view("b")], [view("a")], slots=1).visible, ("b",))

    def test_ablate_kv_lookahead_consistently_in_policy_and_selector(self):
        self.planner = WorkflowPlanner(self.forecaster, ablation="no_kv_lookahead")
        self.bind("a", member("a", widths=(1,)))
        self.bind("b", member("b", widths=(1,)))
        waits = [view("a"), view("b")]
        plan = self.plan(waits, [view("plain")], slots=2, free=6)
        self.assertEqual(plan.visible, ("a", "b"))
        self.assertEqual([r.blocks for r in plan.admissions], [3, 3])

    def test_ablate_handoff_and_fast_track_independently(self):
        for mode in ("no_handoff", "no_fast_track"):
            with self.subTest(mode=mode):
                self.planner = WorkflowPlanner(self.forecaster, ablation=mode, fast_track=True)
                self.bind("a", member("c", widths=(1, 1)))
                self.bind("idle", member("other", widths=(1,)))
                self.planner.record_dispatch("a", 40.0)
                self.planner.finish("a", succeeded=True, prompt=32, generated=8, now=NOW)
                before = self.plan([view("idle")], slots=1, now=NOW + 0.01)
                self.assertEqual(before.handoff_reserved, int(mode == "no_fast_track"))
                self.bind("b", member("c", widths=(1, 1), stage=1))
                after = self.plan([view("b")], slots=1, now=NOW + 0.02)
                self.assertEqual(after.visible, ("b",))
                self.assertEqual(after.fast_track, ("b",) if mode == "no_handoff" else ())

    def test_ablate_standby_cache_and_floor_independently(self):
        for mode in ("full", "no_standby_floor", "no_standby_refill"):
            with self.subTest(mode=mode):
                self.planner = WorkflowPlanner(self.forecaster, ablation=mode)
                for rid in ("a", "b", "c"):
                    self.bind(rid, member(rid, widths=(1,)))
                waits = [view("a", prompt=100), view("b", prompt=90), view("c", prompt=40)]
                plan = self.plan(waits, [view("plain")], slots=1)
                self.assertEqual(plan.visible, ("a",))
                self.assertEqual(plan.standby_filtered, mode == "full")
                self.assertEqual([row.chain_id for row in self.planner.standby], {
                    "full": ["b"], "no_standby_floor": ["b", "c"], "no_standby_refill": [],
                }[mode])

    def test_unit_reward_preserves_probability_and_changes_ranking(self):
        self.planner = WorkflowPlanner(self.forecaster, ablation="unit_reward")
        self.bind("a", member("a", widths=(1,), deadline=100))
        self.bind("b", member("b", widths=(1,), deadline=120))
        plan = self.plan([view("a"), view("b", prompt=100)], [view("plain")], slots=1)
        self.assertEqual(plan.visible, ("a",))  # Equal probability/work: use earlier deadline.
        self.assertEqual(plan.admitted_scores, {"a": 0.01})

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

    @unittest.skipUnless(os.environ.get("OURS_ARTIFACT_FIT"), "needs the frozen FIT bank")
    def test_real_frozen_fit_ranks_complete_cohort(self):
        path = Path(os.environ["OURS_ARTIFACT_FIT"])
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
        self.planner = WorkflowPlanner(self.forecaster, fast_track=True)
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

    def test_zombie_only_protects_live_and_unknown_and_accepts_explicit_zero_fit(self):
        self.planner = WorkflowPlanner(self.forecaster, zombie_only=True)
        for rid, deadline in (("run", 100), ("wait", 120)):
            self.bind(rid, member(rid, widths=(1,), deadline=deadline))
        running = [view("run", prompt=32, generated=20)]
        waiting = [view("wait", prompt=256)]
        args = dict(native_blocks={"run": 5}, free_blocks=40, block_size=16,
                    now=NOW, token_seconds=0.05)
        propose = lambda: self.planner.propose_displacement(waiting, running, **args)
        self.assertIsNone(propose())
        fit = self.forecaster.estimate
        victim = {"probability": 0, "critical_min_seconds": 150, "supported": False}
        self.forecaster.estimate = lambda meta, stage, views, slack, sec: (
            dict(fit(meta, stage, views, slack, sec), **victim)
            if views[0]["request"] == "run" else fit(meta, stage, views, slack, sec)
        )
        self.assertIsNone(propose())
        victim.update(supported=True, score=0)
        self.assertEqual(propose().victim_reasons, ("forecast_zero",))
        victim["critical_min_seconds"] = 98
        self.assertIsNone(propose())
        self.planner.chains["run"].deadline = NOW - 1
        self.assertEqual(propose().victim_reasons, ("expired_or_failed",))

    def test_expired_chain_successor_stays_late_and_never_breaks_displacement(self):
        # Even with zero grace period, an already-expired successor must remain
        # bound as late rather than falling back to highest-priority ordinary.
        self.planner = WorkflowPlanner(self.forecaster, prune_grace_seconds=0.0)
        self.bind("exp_s0", member("exp", stage=0, widths=(1, 1), deadline=10.0))
        self.planner.finish("exp_s0", succeeded=True, prompt=32, generated=8, now=NOW + 12.0)
        self.planner.register("timely_0", member("timely", stage=0, widths=(1,), deadline=100.0),
                              now=NOW + 12.1, wall_now=WALL + 12.1)
        self.assertNotIn("exp", self.planner.chains)
        self.planner.register("exp_s1", member("exp", stage=1, widths=(1, 1), deadline=10.0),
                              now=NOW + 12.2, wall_now=WALL + 12.2)
        self.assertIn("exp_s1", self.planner.bindings)
        plan = self.plan([view("exp_s1"), view("timely_0")], slots=1, now=NOW + 12.2)
        self.assertEqual(plan.visible, ("timely_0",))

        # Unbound ordinary traffic in waiting must not disable workflow displacement.
        self.planner.register("run_exp", member("r_exp", stage=0, widths=(1,), deadline=5.0),
                              now=NOW, wall_now=WALL)
        move = self.planner.propose_displacement(
            [view("plain_unbound"), view("timely_0", prompt=100)], [view("run_exp")],
            native_blocks={"run_exp": 2}, free_blocks=100, block_size=16,
            now=NOW + 12.2, token_seconds=0.05,
        )
        self.assertIsNotNone(move)
        self.assertEqual(move.victims, ("run_exp",))
        self.assertEqual(move.replacement, ("timely_0",))

    def test_late_requests_never_steal_slots_from_wide_cohorts_or_handoffs(self):
        for i in range(3):
            self.bind(f"w{i}", member("wide3", stage=0, index=i, widths=(3, 1), deadline=100.0))
        self.bind("late1", member("late_c1", stage=0, widths=(1,), deadline=1.0))
        self.bind("late2", member("late_c2", stage=0, widths=(1,), deadline=1.0))
        waits = [view(f"w{i}", prompt=120) for i in range(3)] + [view("late1"), view("late2")]
        plan = self.plan(waits, [view("r0")], slots=2, now=NOW + 5.0)
        self.assertEqual(plan.visible, ())
        self.assertTrue(plan.blocked_cohorts)

        # Handoff reservation must also block late requests when waiting has only late work.
        p = WorkflowPlanner(self.forecaster)
        p.register("c0", member("good", stage=0, widths=(1, 1), deadline=100.0), now=NOW, wall_now=WALL)
        first = p.plan([view("c0")], [], slots=1, free_blocks=50, block_size=16, now=NOW, token_seconds=0.05)
        p.record_dispatch("c0", first.admitted_scores["c0"])
        p.finish("c0", succeeded=True, prompt=32, generated=8, now=NOW + 1.0)
        p.register("late0", member("exp_only", stage=0, widths=(1,), deadline=0.5), now=NOW, wall_now=WALL)
        held = p.plan([view("late0")], [], slots=1, free_blocks=50, block_size=16, now=NOW + 1.01, token_seconds=0.05)
        self.assertEqual(held.visible, ())
        self.assertEqual(held.handoff_reserved, 1)
        # Once handoff expires and no live workflow exists, late drains normally.
        drained = p.plan([view("late0")], [], slots=1, free_blocks=50, block_size=16, now=NOW + 1.2, token_seconds=0.05)
        self.assertEqual(drained.visible, ("late0",))

    def test_standby_preserved_across_full_batch_and_tracks_unselected_wide_cohorts(self):
        self.bind("a", member("ca", widths=(1,)))
        self.bind("b", member("cb", widths=(1,)))
        for i in range(3):
            self.bind(f"w{i}", member("cw", index=i, widths=(3, 1)))
        waits = [view("a", prompt=100), view("b", prompt=95)] + [view(f"w{i}", prompt=110) for i in range(3)]
        plan1 = self.plan(waits, slots=1)
        self.assertEqual(plan1.visible, ("a",))
        self.assertTrue(plan1.blocked_cohorts)
        # Standby must exclude already-selected 'ca' and include both 'cw' and 'cb'.
        standby_ids = [s.chain_id for s in self.planner.standby]
        self.assertNotIn("ca", standby_ids)
        self.assertEqual(standby_ids, ["cw", "cb"])

        # A new arrival while slots == 0 must not wipe standby.
        self.bind("c", member("cc", widths=(1,)))
        self.plan(waits[1:] + [view("c", prompt=90)], [view("a", prompt=100)], slots=0, reuse_standby=False)
        self.assertEqual([s.chain_id for s in self.planner.standby], ["cw", "cb"])

        # Promoting 'cb' via standby refill removes it while retaining 'cw'.
        calls_before = self.forecaster.calls
        plan2 = self.plan(waits[1:], [], slots=1, reuse_standby=True, allow_fit=False)
        self.assertEqual(plan2.visible, ("b",))
        self.assertEqual(plan2.standby_refill, ("b",))
        self.assertEqual(self.forecaster.calls, calls_before)
        self.assertEqual([s.chain_id for s in self.planner.standby], ["cw"])

    def test_known_infeasible_successor_cannot_bypass_fit_while_busy(self):
        class CurrentFit(MockForecaster):
            def estimate(self, meta, stage, views, slack, token_seconds):
                g = super().estimate(meta, stage, views, slack, token_seconds)
                return dict(g, probability=0.0, score=0.0) if stage == 1 else g

        self.planner = WorkflowPlanner(CurrentFit(), fast_track=True)
        self.bind("s0", member("follow", widths=(1, 2)))
        self.planner.record_dispatch("s0", 80)
        self.planner.finish("s0", succeeded=True, prompt=32, generated=8, now=NOW)
        for i in range(2):
            self.bind(f"s{i+1}", member("follow", widths=(1, 2), stage=1, index=i))
        self.bind("live", member("live", widths=(1,)))
        waiting = [view("s1"), view("s2"), view("live")]
        calls = self.planner.forecaster.calls
        for _ in range(3):
            skipped = self.plan(waiting, [view("running")], slots=2, now=NOW + 0.01, allow_fit=False)
            self.assertFalse(skipped.fast_track)
            self.assertFalse(skipped.handoff_reserved)
        self.assertEqual(self.planner.forecaster.calls, calls + 1)
        self.assertIsNone(self.planner.chains["follow"].handoff)
        self.assertIsNone(self.planner.chains["follow"].admitted_score)
        p = self.plan(waiting, [view("running")], slots=2, now=NOW + 0.01)
        self.assertEqual(p.visible, ("live",))
        self.assertFalse(p.fast_track)
        self.assertEqual(p.handoff_reserved, 0)
        # Partial execution does not allow the remaining sibling to bypass D1.
        p = self.plan(waiting[1:], [view("s1")], slots=2, now=NOW + 0.02)
        self.assertEqual(p.visible, ("live",))
        # Idle best effort is still intentional, not represented as fast-track.
        p = self.plan(waiting[:2], slots=2, now=NOW + 0.2)
        self.assertEqual(p.visible, ("s1", "s2"))
        self.assertFalse(p.fast_track)

    def test_forecast_growth_does_not_supply_missing_physical_blocks(self):
        self.bind("old", member("old", widths=(1,), deadline=1))
        self.bind("new", member("new", widths=(1,)))
        waiting, running = [view("new", prompt=112, cap=48)], [view("old", prompt=96, cap=64)]
        self.assertEqual(self.planner.lookahead_blocks(waiting[0], 16), 10)
        self.assertEqual(self.planner.lookahead_blocks(running[0], 16), 10)
        args = dict(native_blocks={"old": 6}, running_growth={"old": 4}, block_size=16,
                    now=NOW + 2, token_seconds=0.05)
        self.assertIsNone(self.planner.propose_displacement(waiting, running, free_blocks=2, **args))
        self.assertEqual(
            self.planner.propose_displacement(waiting, running, free_blocks=4, **args).victims, ("old",),
        )
        # Freeing the victim's growth does not pay for the prefix or survivor.
        self.assertIsNone(self.planner.propose_displacement(
            waiting, running, free_blocks=4, prefix_blocks=1, **args,
        ))
        with_survivor = dict(args, running_growth={"old": 4, "survivor": 1})
        self.assertIsNone(self.planner.propose_displacement(
            waiting, running + [view("survivor")], free_blocks=4, **with_survivor,
        ))

    def test_busy_running_does_not_admit_zero_probability_best_effort_single(self):
        class ZeroProbForecaster(MockForecaster):
            def estimate(self, meta, stage, views, slack, token_seconds):
                self.calls += 1
                self.stats["estimate_calls"] += 1
                return dict(probability=0.0, score=0.0, slack_seconds=slack,
                            current_remaining_tokens=64, remaining_work=100.0,
                            expected_credited_tokens=0.0, supported=True,
                            critical_min_seconds=999.0)

        self.planner = WorkflowPlanner(ZeroProbForecaster())
        self.bind("infeas", member("inf_c", widths=(1,), deadline=100.0))
        self.bind("busy", member("busy_c", widths=(1,), deadline=100.0))
        busy_plan = self.plan([view("infeas")], [view("busy")], slots=1)
        self.assertEqual(busy_plan.visible, ())
        idle_plan = self.plan([view("infeas")], [], slots=1)
        self.assertEqual(idle_plan.visible, ("infeas",))

    def test_fast_track_decoupled_from_handoff_ttl_for_expanding_stage(self):
        self.planner = WorkflowPlanner(self.forecaster, fast_track=True)
        self.bind("a0", member("exp_chain", stage=0, widths=(1, 3, 1)))
        self.bind("b0", member("other", stage=0, widths=(1,)))
        first = self.plan([view("a0", prompt=60), view("b0", prompt=40)], slots=1)
        self.planner.record_dispatch("a0", first.admitted_scores["a0"])
        self.planner.finish("a0", succeeded=True, prompt=60, generated=10, now=NOW)
        # Expanding stage 1 (width 3) arrives after the 120ms handoff TTL has expired.
        for i in range(3):
            self.planner.register(f"a1_{i}", member("exp_chain", stage=1, index=i, widths=(1, 3, 1)),
                                  now=NOW + 0.5, wall_now=WALL + 0.5)
        calls_before = self.forecaster.calls
        waits = [view("b0", prompt=40)] + [view(f"a1_{i}", prompt=40) for i in range(3)]
        after = self.plan(waits, slots=3, now=NOW + 0.5)
        self.assertEqual(after.handoff_reserved, 0)
        self.assertEqual(after.fast_track, ("a1_0", "a1_1", "a1_2"))
        self.assertEqual(after.visible, ("a1_0", "a1_1", "a1_2"))
        self.assertEqual(self.forecaster.calls, calls_before + 1)

    def test_displacement_continued_boost_partial_slots_and_zero_recompute_for_expired(self):
        # 1) Stage-1 successor gets 2.0x boost and beats equal-score Stage-0 incumbent (1.5x).
        self.bind("run_s0", member("r_c", stage=0, widths=(1, 1)))
        self.bind("succ_s0", member("s_c", stage=0, widths=(1, 1)))
        self.planner.finish("succ_s0", succeeded=True, prompt=100, generated=10, now=NOW + 1.0)
        self.planner.register("succ_s1", member("s_c", stage=1, widths=(1, 1)),
                              now=NOW + 1.1, wall_now=WALL + 1.1)
        move = self.planner.propose_displacement(
            [view("succ_s1", prompt=100)], [view("run_s0", prompt=100)],
            native_blocks={"run_s0": 4}, free_blocks=100, block_size=16,
            now=NOW + 1.1, token_seconds=0.05,
        )
        self.assertIsNotNone(move)
        self.assertEqual(move.victims, ("run_s0",))
        self.assertEqual(move.replacement, ("succ_s1",))

        # 2) Partial free slots (slots=1): width-3 cohort only needs 2 expired victims (0 recompute).
        p = WorkflowPlanner(self.forecaster)
        p.register("r_e1", member("re1", widths=(1,), deadline=1.0), now=NOW, wall_now=WALL)
        p.register("r_e2", member("re2", widths=(1,), deadline=1.0), now=NOW, wall_now=WALL)
        p.register("r_good", member("rg", widths=(1,), deadline=100.0), now=NOW, wall_now=WALL)
        for i in range(3):
            p.register(f"w{i}", member("wide3", index=i, widths=(3, 1), deadline=100.0), now=NOW, wall_now=WALL)
        move2 = p.propose_displacement(
            [view(f"w{i}", prompt=80) for i in range(3)],
            [view("r_e1", prompt=500), view("r_e2", prompt=500), view("r_good", prompt=500)],
            native_blocks={"r_e1": 4, "r_e2": 4, "r_good": 4}, free_blocks=100,
            block_size=16, now=NOW + 5.0, token_seconds=0.05, slots=1,
        )
        self.assertIsNotNone(move2)
        self.assertEqual(set(move2.victims), {"r_e1", "r_e2"})
        self.assertEqual(set(move2.replacement), {"w0", "w1", "w2"})
        self.assertAlmostEqual(move2.effective_score, 80.0)

    def test_displacement_prices_dropped_cohorts_and_keeps_compatible_ones(self):
        self.planner = WorkflowPlanner(self.forecaster, wide_hold_seconds=0)
        for rid in ("strong", "weak"):
            self.bind(rid, member(rid, widths=(1,)))
        for rid in ("old1", "old2"):
            self.bind(rid, member(rid, widths=(1,), deadline=1))
        for i in range(3):
            self.bind(f"w{i}", member("wide", widths=(3,), index=i))
        waits = [view("strong", prompt=100), view("weak", prompt=10)]
        waits += [view(f"w{i}", prompt=40) for i in range(3)]
        running = [view("old1"), view("old2")]
        p = self.plan(waits, running, slots=2, now=NOW + 1)
        self.assertEqual(p.visible, ("strong", "weak"))
        opts = dict(slots=p.remaining_slots, admissions=p.admissions, free_blocks=100,
                    block_size=16, now=NOW + 1, token_seconds=0.05)
        self.assertIsNone(self.planner.propose_displacement(
            waits, running[:1], native_blocks={"old1": 8}, **opts,
        ))
        move = self.planner.propose_displacement(
            waits, running, native_blocks={"old1": 8, "old2": 8}, **opts,
        )
        self.assertEqual(move.retained, ("strong",))
        self.assertEqual(move.dropped, ("weak",))
        self.assertEqual(move.victims, ("old1", "old2"))
        self.assertEqual(move.replacement, ("w0", "w1", "w2"))

    def test_displacement_cannot_drop_half_a_planned_cohort_for_kv(self):
        for i in range(2):
            self.bind(f"keep{i}", member("keep", index=i, widths=(2,)))
            self.bind(f"w{i}", member("wide", index=i, widths=(2,)))
        for rid in ("old1", "old2"):
            self.bind(rid, member(rid, widths=(1,), deadline=1))
        waits = [view(f"w{i}", prompt=40) for i in range(2)]
        waits += [view(f"keep{i}", prompt=100) for i in range(2)]
        opts = dict(slots=2, admissions=(Admission(("keep0", "keep1"), 18, 100.0),),
                    free_blocks=8, block_size=16, now=NOW + 1, token_seconds=0.05)
        running = [view("old1"), view("old2")]
        self.assertIsNone(self.planner.propose_displacement(
            waits, running, native_blocks={"old1": 8, "old2": 8}, **opts,
        ))
        move = self.planner.propose_displacement(
            waits, running, native_blocks={"old1": 10, "old2": 10}, **opts,
        )
        self.assertEqual(move.retained, ("keep0", "keep1"))
        self.assertFalse(move.dropped)

    def test_expanding_successor_can_spend_own_handoff_but_not_anothers(self):
        self.planner = WorkflowPlanner(self.forecaster, fast_track=True)
        for cid in ("expanding", "other"):
            self.bind(f"{cid}0", member(cid, widths=(1, 3)))
            self.planner.record_dispatch(f"{cid}0", 40)
            self.planner.finish(f"{cid}0", succeeded=True, prompt=32, generated=8, now=NOW)
        for i in range(3):
            self.bind(f"a{i}", member("expanding", stage=1, index=i, widths=(1, 3)))
        self.bind("old", member("expired", widths=(1,), deadline=0.01))
        waits = [view(f"a{i}", prompt=80) for i in range(3)]
        runs = [view("old")]
        opts = dict(native_blocks={"old": 8}, free_blocks=100, block_size=16,
                    now=NOW + 0.02, token_seconds=0.05)
        p = self.plan(waits, runs, slots=3, now=NOW + 0.02)
        self.assertEqual(p.handoff_by_chain, {"expanding": 1, "other": 1})
        self.assertEqual(p.remaining_slots, 1)
        move = self.planner.propose_displacement(
            waits, runs, slots=p.remaining_slots, handoff_by_chain=p.handoff_by_chain, **opts,
        )
        self.assertEqual(move.victims, ("old",))
        self.assertEqual(move.replacement, ("a0", "a1", "a2"))
        self.assertIsNone(self.planner.propose_displacement(
            waits, runs, slots=p.remaining_slots,
            handoff_by_chain={"expanding": 0, "other": 2}, **opts,
        ))

    def test_expired_partial_cohort_can_release_just_its_running_member(self):
        for i in range(2):
            self.bind(f"late{i}", member("old", index=i, widths=(2,), deadline=1))
        self.bind("urgent", member("urgent", widths=(1,)))
        move = self.planner.propose_displacement(
            [view("late1"), view("urgent", prompt=100)], [view("late0")],
            native_blocks={"late0": 8}, free_blocks=100, block_size=16,
            now=NOW + 2, token_seconds=0.05,
        )
        self.assertEqual(move.victims, ("late0",))
        self.assertEqual(move.replacement, ("urgent",))
        self.assertIn("late0", self.planner.bindings)

    def test_wide_owner_gets_first_try_and_fallback_preserves_the_bank(self):
        for i in range(3):
            self.bind(f"w{i}", member("wide", widths=(3,), index=i))
        for rid in ("r0", "r1", "urgent"):
            self.bind(rid, member(rid, widths=(1,)))
        running = [view("r0", prompt=40), view("r1", prompt=40)]
        wide = [view(f"w{i}", prompt=20) for i in range(3)]
        urgent = [view("urgent", prompt=300)]
        opts = dict(native_blocks={"r0": 8, "r1": 8}, free_blocks=100, block_size=16,
                    now=NOW + 2, token_seconds=0.05, slots=1, target_chain="wide", wide_reserved=1)
        self.assertIsNone(self.planner.propose_displacement(wide, running, **opts))
        move = self.planner.propose_displacement(urgent + wide, running, **opts)
        self.assertEqual(move.replacement, ("urgent",))
        self.assertEqual(len(move.victims), 1)  # Uses the new slot, not the banked one.
        move = self.planner.propose_displacement(
            urgent + [replace(r, prompt=200) for r in wide], running, **opts,
        )
        self.assertEqual(move.replacement, ("w0", "w1", "w2"))
        self.assertEqual(len(move.victims), 2)

    def test_equally_priced_victim_prefers_actual_kv_release(self):
        for rid in ("a_small", "z_large"):
            self.bind(rid, member(rid, widths=(1,), deadline=1))
        self.bind("urgent", member("urgent", widths=(1,)))
        move = self.planner.propose_displacement(
            [view("urgent", prompt=112, cap=48)], [view("a_small"), view("z_large")],
            native_blocks={"a_small": 2, "z_large": 9}, free_blocks=1, block_size=16,
            now=NOW + 2, token_seconds=0.05,
        )
        self.assertEqual(move.victims, ("z_large",))

    def test_aged_wide_cohort_banks_slots_then_dispatches_whole(self):
        for i in range(3):
            self.bind(f"w{i}", member("wide", widths=(3, 1), index=i))
        self.bind("narrow", member("narrow", widths=(1,)))
        # Native Request.arrival_time is wall time; reservation aging uses registration's monotonic time.
        waits = [replace(view(f"w{i}", prompt=20), arrival=WALL) for i in range(3)]
        waits.append(view("narrow", prompt=100))
        running = [view("plain")]
        self.assertEqual(self.plan(waits, running, slots=1).visible, ("narrow",))
        self.assertFalse(self.planner.standby)  # Score floor must not hide the wide request from banking.
        for slots in (1, 2):
            p = self.plan(waits, running, slots=slots, now=NOW + 1 + slots / 10,
                          allow_fit=False, reuse_standby=True)
            self.assertEqual(p.visible, ())
            self.assertEqual(p.wide_reserved, slots)
            self.assertEqual(p.wide_target, "wide")
        p = self.plan(waits, running, slots=3, now=NOW + 1.5, allow_fit=False)
        self.assertEqual(p.wide_admitted, ("w0", "w1", "w2"))
        self.planner.record_dispatch("w0", p.admitted_scores["w0"], now=NOW + 1.5)
        self.assertIsNone(self.planner._wide_hold)
        self.assertAlmostEqual(self.planner._wide_retry_at, NOW + 3.5)

    def test_early_wide_cancellation_starts_cooldown_now(self):
        for cause in ("kv", "abort"):
            with self.subTest(cause=cause):
                self.planner = WorkflowPlanner(self.forecaster)
                for i in range(3):
                    self.bind(f"w{i}", member("wide", widths=(3,), index=i))
                waits = [view(f"w{i}") for i in range(3)]
                running = [view("plain")]
                self.assertEqual(self.plan(waits, running, slots=1, now=NOW + 1.1).wide_reserved, 1)
                if cause == "kv":
                    self.plan(waits, running, slots=1, now=NOW + 1.2, free=1)
                else:
                    self.planner.finish("w0", succeeded=False, prompt=32, generated=0, now=NOW + 1.2)
                self.assertIsNone(self.planner._wide_hold)
                self.assertAlmostEqual(self.planner._wide_retry_at, NOW + 3.2)

    def test_wide_bank_expires_and_has_a_cooldown(self):
        for i in range(3):
            self.bind(f"w{i}", member("wide", widths=(3, 1), index=i))
        self.bind("narrow", member("narrow", widths=(1,)))
        waits = [view(f"w{i}") for i in range(3)] + [view("narrow", prompt=100)]
        running = [view("plain")]
        held = self.plan(waits, running, slots=1, now=NOW + 1.1)
        self.assertEqual(held.wide_reserved, 1)
        self.assertAlmostEqual(held.refresh_at, NOW + 3.1)
        released = self.plan(waits, running, slots=1, now=NOW + 3.2)
        self.assertEqual(released.wide_reserved, 0)
        self.assertEqual(released.visible, ("narrow",))
        self.assertAlmostEqual(released.refresh_at, NOW + 5.1)

    def test_disabled_wide_bank_leaves_narrow_admission_unchanged(self):
        self.planner = WorkflowPlanner(self.forecaster, wide_hold_seconds=0)
        for i in range(3):
            self.bind(f"w{i}", member("wide", widths=(3,), index=i))
        self.bind("narrow", member("narrow", widths=(1,)))
        waits = [view(f"w{i}", prompt=50) for i in range(3)] + [view("narrow")]
        result = self.plan(waits, [view("running")], slots=1, now=NOW + 3)
        self.assertEqual(result.visible, ("narrow",))
        self.assertFalse(result.wide_reserved)
        self.assertIsNone(result.wide_target)

    def test_no_future_credit_omits_only_successor_credit(self):
        record = {
            "id": "donor-1",
            "domain": "bbh",
            "stages": [
                {"inputs": [100], "outputs": [40]},
                {"inputs": [200], "outputs": [60]},
            ],
        }
        full = StageForecaster({"records": [record]})
        ablated = full.fork(include_future_credit=False)
        meta = {"chain_domain": "bbh", "stages": 2, "widths": (1, 1),
                "observed": {}, "neighbor_cache": {}, "generation_caps": (256, 256)}
        views = [{"member": 0, "declared_input": 100, "prompt": 100,
                  "prefill_tokens": 100, "generated": 0, "max_tokens": 256}]
        est_full = full.estimate(meta, 0, views, slack=30.0, token_seconds=0.05)
        est_no_fc = ablated.estimate(
            dict(meta, neighbor_cache={}), 0, views, slack=30.0, token_seconds=0.05
        )
        self.assertAlmostEqual(est_full["probability"], est_no_fc["probability"])
        self.assertAlmostEqual(est_full["remaining_work"], est_no_fc["remaining_work"])
        # Stage 0 credit = 100 + 8*40 = 420; Stage 1 future_credit = 200 + 8*60 = 680.
        self.assertAlmostEqual(est_full["expected_credited_tokens"], 1100.0)
        self.assertAlmostEqual(est_no_fc["expected_credited_tokens"], 420.0)
        self.assertLess(est_no_fc["score"], est_full["score"])

    def test_default_planner_routes_successors_through_fit_without_fast_track(self):
        self.assertFalse(self.planner.fast_track)
        self.bind("a0", member("c", widths=(1, 1)))
        self.planner.record_dispatch("a0", 50.0)
        self.planner.finish("a0", succeeded=True, prompt=32, generated=8, now=NOW)
        self.bind("a1", member("c", widths=(1, 1), stage=1))
        plan = self.plan([view("a1")], slots=1, now=NOW + 0.02)
        self.assertEqual(plan.visible, ("a1",))
        self.assertEqual(plan.fast_track, ())

    def test_kv_bandwidth_work_penalizes_long_context_decode_hbm_traffic(self):
        short_rec = {
            "id": "short-1",
            "domain": "bbh",
            "stages": [{"inputs": [500], "outputs": [200]}],
        }
        long_rec = {
            "id": "long-1",
            "domain": "deepresearch",
            "stages": [{"inputs": [4000], "outputs": [200]}],
        }
        legacy = StageForecaster({"records": [short_rec, long_rec]})
        kvbw = StageForecaster({"records": [short_rec, long_rec]}, kv_bw_crossover=1000.0)
        short_meta = {"chain_domain": "bbh", "stages": 1, "widths": (1,),
                      "observed": {}, "neighbor_cache": {}, "generation_caps": (512,)}
        long_meta = {"chain_domain": "deepresearch", "stages": 1, "widths": (1,),
                     "observed": {}, "neighbor_cache": {}, "generation_caps": (512,)}
        sv = [{"member": 0, "declared_input": 500, "prompt": 500,
               "prefill_tokens": 500, "generated": 0, "max_tokens": 512}]
        lv = [{"member": 0, "declared_input": 4000, "prompt": 4000,
               "prefill_tokens": 4000, "generated": 0, "max_tokens": 512}]
        # Legacy token-count work over-scores the 4000-token context chain.
        self.assertGreater(
            legacy.estimate(dict(long_meta, neighbor_cache={}), 0, lv, 30.0, 0.05)["score"],
            legacy.estimate(dict(short_meta, neighbor_cache={}), 0, sv, 30.0, 0.05)["score"],
        )
        # HBM KV-bandwidth work accounts for 4x+ KV reads per decode token -> short context wins!
        e_long = kvbw.estimate(dict(long_meta, neighbor_cache={}), 0, lv, 30.0, 0.05)
        e_short = kvbw.estimate(dict(short_meta, neighbor_cache={}), 0, sv, 30.0, 0.05)
        self.assertGreater(e_short["score"], e_long["score"])
        # Exact work check: 200 * (1 + (500 + 100)/1000) + 500/256 = 320 + 1.953125
        self.assertAlmostEqual(e_short["remaining_work"], 320.0 + 500.0 / 256.0, places=5)

    def test_stage0_median_gate_filters_low_probability_roots_but_keeps_successors(self):
        class SplitProbForecaster(MockForecaster):
            def estimate(self, meta, stage, views, slack, token_seconds):
                g = super().estimate(meta, stage, views, slack, token_seconds)
                rid = views[0]["request"]
                prob = 0.25 if rid.startswith("risky") else 0.5
                return dict(g, probability=prob, critical_min_seconds=10.0,
                            critical_median_seconds=200.0 if prob < 0.5 else 40.0)

        self.planner = WorkflowPlanner(SplitProbForecaster())
        self.bind("risky0", member("r0", stage=0, widths=(1, 1)))
        self.bind("safe0", member("s0", stage=0, widths=(1, 1)))
        plan = self.plan([view("risky0", prompt=200), view("safe0", prompt=50)], [view("busy")], slots=2)
        self.assertEqual(plan.visible, ("safe0",))
        # Already-admitted Stage-1 successor with p=0.25 is still allowed to finish.
        self.planner.finish("safe0", succeeded=True, prompt=50, generated=8, now=NOW)
        self.bind("risky_s1", member("s0", stage=1, widths=(1, 1)))
        plan_s1 = self.plan([view("risky_s1", prompt=50)], [view("busy")], slots=1)
        self.assertEqual(plan_s1.visible, ("risky_s1",))
        # Ablation no_median_gate restores p > 0 for Stage-0.
        self.planner = WorkflowPlanner(SplitProbForecaster(), ablation="no_median_gate")
        self.bind("risky0", member("r0", stage=0, widths=(1,)))
        plan_abl = self.plan([view("risky0", prompt=200)], [view("busy")], slots=1)
        self.assertEqual(plan_abl.visible, ("risky0",))

    def test_stage0_kv_knee_cap_bounds_roots_without_blocking_successors(self):
        self.bind("s0_done", member("inc", stage=0, widths=(1, 1)))
        self.planner.finish("s0_done", succeeded=True, prompt=32, generated=8, now=NOW)
        self.bind("s1_cont", member("inc", stage=1, widths=(1, 1)))
        self.bind("new_root", member("new", stage=0, widths=(1,)))
        # Running GPU at the HBM knee (stage0_free_blocks=0): Stage-0 must NOT bypass,
        # while Stage-1 successor uses full physical free_blocks=50.
        plan = self.planner.plan(
            [view("new_root", prompt=200), view("s1_cont", prompt=32)],
            [view("busy")], slots=4, free_blocks=50, block_size=16,
            now=NOW, token_seconds=0.05, stage0_free_blocks=0,
        )
        self.assertEqual(plan.visible, ("s1_cont",))
        self.assertTrue(plan.kv_deferred)
        # Standby refill also enforces stage0_free_blocks=0 for Stage-0 entries.
        refill_blocked = self.planner.plan(
            [view("new_root", prompt=200)], [view("busy")],
            slots=4, free_blocks=50, block_size=16, now=NOW + 0.01,
            token_seconds=0.05, reuse_standby=True, allow_fit=False,
            stage0_free_blocks=0,
        )
        self.assertEqual(refill_blocked.visible, ())
        self.assertTrue(refill_blocked.kv_deferred)
        # Idle fallback must respect the same Stage-0 budget.
        idle = self.planner.plan(
            [view("new_root", prompt=200)], [],
            slots=4, free_blocks=50, block_size=16, now=NOW + 0.02,
            token_seconds=0.05, stage0_free_blocks=0,
        )
        self.assertEqual(idle.visible, ())
        self.assertTrue(idle.kv_deferred)
        recovered = self.planner.plan(
            [view("new_root", prompt=200)], [], slots=4, free_blocks=50,
            block_size=16, now=NOW + 0.03, token_seconds=0.05, stage0_free_blocks=16,
        )
        self.assertEqual(recovered.visible, ("new_root",))

    def test_missing_donors_share_the_stage0_budget(self):
        self.planner = WorkflowPlanner(StageForecaster())
        for rid in ("a", "b"):
            self.bind(rid, member(rid, widths=(1,)))
        plan = self.planner.plan(
            [view("a"), view("b")], [], slots=2, free_blocks=20,
            block_size=16, now=NOW, token_seconds=0.05, stage0_free_blocks=5,
        )
        self.assertEqual(plan.visible, ("a",))
        self.assertTrue(plan.kv_deferred)

    def test_myopic_stage_omits_all_future_stage_components_symmetrically(self):
        record = {
            "id": "donor-myopic",
            "domain": "bbh",
            "stages": [
                {"inputs": [100], "outputs": [40]},
                {"inputs": [200], "outputs": [200]},
            ],
        }
        full = StageForecaster({"records": [record]})
        myopic = full.fork(
            include_future_work=False,
            include_future_critical=False,
            include_future_credit=False,
        )
        meta = {"chain_domain": "bbh", "stages": 2, "widths": (1, 1),
                "observed": {}, "neighbor_cache": {}, "generation_caps": (256, 256)}
        views = [{"member": 0, "declared_input": 100, "prompt": 100,
                  "prefill_tokens": 100, "generated": 0, "max_tokens": 256}]
        # Slack 5s is enough for Stage 0 (~3.4s) but not full chain (~16s).
        e_full = full.estimate(dict(meta, neighbor_cache={}), 0, views, slack=5.0, token_seconds=0.05)
        e_myopic = myopic.estimate(dict(meta, neighbor_cache={}), 0, views, slack=5.0, token_seconds=0.05)
        self.assertEqual(e_full["probability"], 0.0)
        self.assertEqual(e_myopic["probability"], 1.0)
        self.assertLess(e_myopic["remaining_work"], e_full["remaining_work"])
        self.assertAlmostEqual(e_myopic["expected_credited_tokens"], 100.0 + 8 * 40.0)

    def test_qwen3_moe_geomean_and_qwen14b_tp2_kv_shape(self):
        from types import SimpleNamespace
        from ours1.qwen3_moe_profile import (
            active_mlp_params_per_layer,
            resident_mlp_params_per_layer,
            verify_tp2_kv_shape,
        )
        import math

        qwen3_hf = SimpleNamespace(
            model_type="qwen3_moe", decoder_sparse_step=1, mlp_only_layers=[],
            num_hidden_layers=48, hidden_size=2048, num_attention_heads=32,
            num_key_value_heads=4, head_dim=128, vocab_size=151936,
            num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768,
            tie_word_embeddings=False,
        )
        qwen14_hf = SimpleNamespace(
            model_type="qwen2", num_hidden_layers=48, hidden_size=5120,
            intermediate_size=13824, num_attention_heads=40, num_key_value_heads=8,
            vocab_size=152064, tie_word_embeddings=False,
        )
        verify_tp2_kv_shape(qwen3_hf, SimpleNamespace(num_kv_heads=2, head_size=128))
        verify_tp2_kv_shape(qwen14_hf, SimpleNamespace(num_kv_heads=4, head_size=128))
        res = resident_mlp_params_per_layer(qwen3_hf)
        act = active_mlp_params_per_layer(qwen3_hf)
        self.assertGreater(res, act * 10)
        # Verify geomean K_parity/2 lands near ~102k tokens (~11.5% of 886k KV pool).
        qkv_o = 2 * 2048 * (32 * 128) + 2 * 2048 * (4 * 128)
        embed = 2 * 151936 * 2048
        p_res = 48 * (qkv_o + res) + embed
        p_act = 48 * (qkv_o + act) + embed
        k_parity = math.sqrt(p_res * p_act) * 2 / (2 * 48 * 4 * 128 * 2)
        self.assertGreater(k_parity / 2, 95_000)
        self.assertLess(k_parity / 2, 110_000)


if __name__ == "__main__":
    unittest.main()
