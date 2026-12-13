"""CPU-only test with the real pinned scheduler and synthetic worker output."""

import json
import os
import time
import unittest
from unittest.mock import patch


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
        # These regressions also cover the legacy policy used as the measured
        # reference; do not lose that coverage when release defaults change.
        with patch.dict(os.environ, {"OURS1_V1_TUNING": "baseline"}):
            self.scheduler = ChainScheduler(cfg, cache, StructuredOutputManager(cfg), block_size=16)
        self.cfg, self.cache, self.structured = cfg, cache, StructuredOutputManager(cfg)
        self.deadline = time.time() + 120

    def request(self, rid, *, stage=0, member=0, metadata=True):
        from vllm import SamplingParams
        from vllm.v1.request import Request

        fields = dict(chain_id="test", domain="bbh", stage=stage, member=member,
                      stage_widths=[2, 1], deadline_unix_s=self.deadline,
                      generation_caps=[1, 1])
        params = SamplingParams(max_tokens=1, extra_args={"ours1": json.dumps(fields)} if metadata else None)
        return Request(rid, [10, 11, 12], params, None)

    @staticmethod
    def _runner_output(ids, sampled_token_ids):
        import inspect
        from vllm.v1.outputs import ModelRunnerOutput

        kwargs = dict(req_ids=ids, sampled_token_ids=sampled_token_ids)
        if "req_id_to_index" in inspect.signature(ModelRunnerOutput).parameters:
            kwargs["req_id_to_index"] = {rid: i for i, rid in enumerate(ids)}
        return ModelRunnerOutput(**kwargs)

    def finish_step(self, step):
        ids = list(step.num_scheduled_tokens)
        self.scheduler.update_from_output(step, self._runner_output(ids, [[20] for _ in ids]))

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

    def test_decode_clock_charges_mixed_steps_and_counts_actual_output(self):
        from vllm import SamplingParams
        from vllm.v1.outputs import ModelRunnerOutput
        from vllm.v1.request import Request

        s = self.scheduler
        s.max_num_active_reqs = s.max_num_running_reqs = 5
        for i in range(4):
            s.add_request(Request(str(i), [10] * 3, SamplingParams(max_tokens=16), None))
        self.finish_step(s.schedule())
        self.assertIsNone(s._workflow_decode_sample)  # Initial prefill is not a decode sample.
        s.add_request(Request("prefill", [10] * 32, SamplingParams(max_tokens=16), None))
        with patch.object(s._workflow_decode_clock, "observe") as observe:
            step = s.schedule()
            self.assertGreater(step.num_scheduled_tokens["prefill"], 1)
            self.assertTrue(all(step.num_scheduled_tokens[str(i)] == 1 for i in range(4)))
            ids = list(reversed(step.num_scheduled_tokens))
            s.update_from_output(step, self._runner_output(
                ids, [[] if rid == "3" else [20] for rid in ids],
            ))
            self.assertEqual(observe.call_args.args[1:], (4, 3))

    def test_both_arms_schedule_declared_cap_but_stop_at_frozen_target(self):
        from ours1.v1_replay import ReplayScheduler, TARGET_KEY
        from vllm import SamplingParams
        from vllm.v1.outputs import ModelRunnerOutput
        from vllm.v1.request import Request, RequestStatus

        native = ReplayScheduler(self.cfg, self.cache, self.structured, block_size=16)
        for scheduler in (native, self.scheduler):
            with self.subTest(arm=type(scheduler).__name__):
                params = SamplingParams(max_tokens=16, ignore_eos=True,
                                        extra_args={TARGET_KEY: 2})
                request = Request("frozen", [1, 2, 3], params, None)
                scheduler.add_request(request)
                self.assertNotIn(TARGET_KEY, params.extra_args or {})
                for i in range(2):
                    self.assertEqual(request.max_tokens, 16)
                    step = scheduler.schedule()
                    self.assertIn("frozen", step.num_scheduled_tokens)
                    scheduler.update_from_output(step, self._runner_output(
                        ["frozen"], [[20]],
                    ))
                    self.assertEqual(request.max_tokens, 16)
                    self.assertEqual(params.max_tokens, 16)
                    self.assertEqual(request.num_output_tokens, i + 1)
                self.assertEqual(request.status, RequestStatus.FINISHED_LENGTH_CAPPED)
                self.assertFalse(scheduler._replay_targets)
                self.assertFalse(scheduler.requests)

    def test_full_batch_uses_native_recompute_and_does_not_resume_victim_in_same_step(self):
        from test_policy import MockForecaster
        from vllm import SamplingParams
        from vllm.v1.request import Request, RequestStatus

        scheduler = self.scheduler
        scheduler._workflow_allow_preemption = True
        scheduler.workflow_planner.forecaster = MockForecaster()

        def cohort(rid, prompt_len):
            meta = dict(chain_id=rid, domain="bbh", stage_widths=[1], stage=0, member=0,
                        deadline_unix_s=self.deadline, generation_caps=[16])
            return Request(
                rid, [10] * prompt_len,
                SamplingParams(max_tokens=16, extra_args={"ours1": json.dumps(meta)}), None,
            )

        a, b = cohort("a", 8), cohort("b", 8)
        scheduler.add_request(a)
        scheduler.add_request(b)
        first = scheduler.schedule()
        self.assertEqual(set(first.num_scheduled_tokens), {"a", "b"})
        self.finish_step(first)
        scheduler.add_request(cohort("urgent", 64))
        step = scheduler.schedule()
        self.assertIn("urgent", step.num_scheduled_tokens)
        self.assertEqual(len(step.preempted_req_ids), 1)
        victim = scheduler.requests[next(iter(step.preempted_req_ids))]
        self.assertNotIn(victim.request_id, step.num_scheduled_tokens)
        self.assertEqual(victim.status, RequestStatus.PREEMPTED)
        self.assertEqual(victim.num_computed_tokens, 0)
        self.assertEqual(victim.num_output_tokens, 1)

    def test_full_batch_fast_path_keeps_hidden_order_and_abort(self):
        from unittest.mock import patch
        from test_policy import MockForecaster
        from vllm.v1.request import RequestStatus

        s = self.scheduler
        s.workflow_planner.forecaster = MockForecaster()
        s._workflow_full_batch_fast = True
        for rid in ("a", "b"):
            s.add_request(self._ranked_request(rid, rid))
        self.finish_step(s.schedule())
        for rid in ("c", "d"):
            s.add_request(self._ranked_request(rid, rid))
        waiting = s.waiting
        with patch.object(s, "_schedule_hidden_waiting", wraps=s._schedule_hidden_waiting) as fast:
            step = s.schedule()
            fast.assert_called_once()
        self.assertEqual(set(step.num_scheduled_tokens), {"a", "b"})
        self.assertIs(s.waiting, waiting)
        self.assertEqual([r.request_id for r in waiting], ["c", "d"])
        self.finish_step(step)
        s.finish_requests("c", RequestStatus.FINISHED_ABORTED)
        self.assertEqual([r.request_id for r in waiting], ["d"])
        self.assertNotIn("c", s.workflow_planner.bindings)

    def test_hidden_waiting_restores_native_reinserts_in_exact_order_on_exception(self):
        from unittest.mock import patch
        from ours1.v1_replay import ReplayScheduler

        s = self.scheduler
        waiting = s.waiting
        waiting.extend(["pending-1", "pending-2"])

        def native(throttle):
            self.assertFalse(s.waiting)
            s.waiting.prepend_request("preempted-1")
            s.waiting.prepend_request("preempted-2")
            raise RuntimeError("synthetic failure")

        with patch.object(ReplayScheduler, "schedule", side_effect=native):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                s._schedule_hidden_waiting(False)
        self.assertIs(s.waiting, waiting)
        self.assertEqual(list(waiting), ["preempted-2", "preempted-1", "pending-1", "pending-2"])

    def test_partial_slot_displacement_rescues_wide_cohort_and_respects_cooldown(self):
        from test_policy import MockForecaster
        from vllm import SamplingParams
        from vllm.v1.request import Request

        scheduler = self.scheduler
        scheduler._workflow_allow_preemption = True
        scheduler.workflow_planner.forecaster = MockForecaster()

        def req(rid, cid, *, widths, member=0, prompt_len=8, deadline=None):
            meta = dict(chain_id=cid, domain="bbh", stage_widths=widths, stage=0, member=member,
                        deadline_unix_s=self.deadline if deadline is None else deadline,
                        generation_caps=[16])
            return Request(
                rid, [10] * prompt_len,
                SamplingParams(max_tokens=16, extra_args={"ours1": json.dumps(meta)}), None,
            )

        # Fill 1 of 2 slots with an already-overdue chain, leaving slots=1.
        scheduler.add_request(req("old", "old_c", widths=[1], prompt_len=8, deadline=time.time() + 0.01))
        step1 = scheduler.schedule()
        self.assertEqual(set(step1.num_scheduled_tokens), {"old"})
        self.finish_step(step1)
        time.sleep(0.03)
        # Now a width-2 cohort arrives while slots=1; partial-slot displacement should evict 'old'.
        wide_deadline = time.time() + 120.0
        scheduler.add_request(req("w0", "wide", widths=[2], member=0, prompt_len=64, deadline=wide_deadline))
        scheduler.add_request(req("w1", "wide", widths=[2], member=1, prompt_len=64, deadline=wide_deadline))
        step2 = scheduler.schedule()
        self.assertEqual(set(step2.preempted_req_ids), {"old"})
        self.assertTrue({"w0", "w1"}.issubset(set(step2.num_scheduled_tokens)))

    def test_event_driven_cooldown_catches_missed_arrivals(self):
        from test_policy import MockForecaster
        from vllm import SamplingParams
        from vllm.v1.request import Request

        scheduler = self.scheduler
        forecaster = MockForecaster()
        scheduler.workflow_planner.forecaster = forecaster

        def req(rid, cid, prompt_len=8):
            meta = dict(chain_id=cid, domain="bbh", stage_widths=[1], stage=0, member=0,
                        deadline_unix_s=time.time() + 120.0, generation_caps=[16])
            return Request(
                rid, [10] * prompt_len,
                SamplingParams(max_tokens=16, extra_args={"ours1": json.dumps(meta)}), None,
            )

        # Step 0: admit 'a' with FIT (slots=2 -> 1 after 'a' starts).
        scheduler.add_request(req("a", "ca", prompt_len=16))
        s0 = scheduler.schedule()
        self.assertEqual(set(s0.num_scheduled_tokens), {"a"})
        calls_after_s0 = forecaster.calls
        self.assertGreater(calls_after_s0, 0)
        self.finish_step(s0)

        # Arrival during 15-step cooldown with slots=1 should NOT trigger full FIT yet.
        scheduler.add_request(req("b", "cb", prompt_len=32))
        s1 = scheduler.schedule()
        self.assertEqual(forecaster.calls, calls_after_s0)
        self.assertEqual(set(s1.num_scheduled_tokens), {"a"})
        self.finish_step(s1)

        # Once cooldown expires, the previously unplanned arrival 'b' MUST trigger FIT and admit.
        scheduler.current_step += scheduler._workflow_plan_cooldown
        s2 = scheduler.schedule()
        self.assertGreater(forecaster.calls, calls_after_s0)
        self.assertIn("b", s2.num_scheduled_tokens)

    def _ranked_request(self, rid, cid, *, width=1, member=0, prompt=8, cap=64):
        from vllm import SamplingParams
        from vllm.v1.request import Request

        meta = dict(chain_id=cid, domain="bbh", stage_widths=[width], stage=0, member=member,
                    deadline_unix_s=self.deadline, generation_caps=[cap])
        return Request(rid, [10] * prompt,
                       SamplingParams(max_tokens=cap, extra_args={"ours1": json.dumps(meta)}), None)

    def _kv_pressure_case(self):
        from ours1.v1_policy import Plan
        from test_policy import MockForecaster

        s = self.scheduler
        s.workflow_planner.forecaster = MockForecaster()
        old = self._ranked_request("old", "old", prompt=96)
        s.add_request(old)
        self.finish_step(s.schedule())
        s.workflow_planner.chains["old"].deadline = time.monotonic() - 1
        urgent = self._ranked_request("urgent", "urgent", prompt=112, cap=48)
        s.add_request(urgent)
        s._workflow_plan = Plan((), remaining_slots=1)
        pool = s.kv_cache_manager.block_pool
        pins = pool.get_new_blocks(pool.get_num_free_blocks() - 2)
        self.addCleanup(pool.free_blocks, pins)
        self.assertEqual(s._workflow_kv_usage(s._workflow_view(old)), (6, 4))
        return s, pool, pins, old, urgent

    def test_native_allocator_rejects_eight_blocks_then_admits_at_ten(self):
        from unittest.mock import patch
        from ours1.v1_policy import Displacement
        from vllm.v1.request import RequestStatus

        s, pool, pins, old, urgent = self._kv_pressure_case()

        def try_move():
            s._workflow_displace([urgent], [old], pool.get_num_free_blocks(), time.monotonic(), 0.05)

        try_move()
        self.assertEqual(old.status, RequestStatus.RUNNING)
        self.assertEqual(pool.get_num_free_blocks(), 2)
        # An optimistic proposal still cannot pass the native preflight.
        with patch.object(s.workflow_planner, "propose_displacement",
                          return_value=Displacement(("old",), ("urgent",), 1.0, 1.0, 0.0)):
            try_move()
        self.assertEqual(old.status, RequestStatus.RUNNING)
        self.assertEqual(pool.get_num_free_blocks(), 2)
        pool.free_blocks(pins[:2])
        del pins[:2]
        try_move()
        self.assertEqual(old.status, RequestStatus.PREEMPTED)
        self.assertEqual(pool.get_num_free_blocks(), 10)
        self.assertEqual(s._workflow_plan.visible, ("urgent",))
        step = s.schedule()
        self.assertEqual({req.req_id for req in step.scheduled_new_reqs}, {"urgent"})
        self.assertLess(pool.get_num_free_blocks(), 10)

    def test_native_displacement_fails_closed_if_release_is_short(self):
        from unittest.mock import patch
        from vllm.v1.request import RequestStatus

        s, pool, pins, old, urgent = self._kv_pressure_case()
        pool.free_blocks(pins[:2])
        del pins[:2]
        real_preempt = s._preempt_request

        def short_release(request, stamp):
            real_preempt(request, stamp)
            pins.extend(pool.get_new_blocks(1))

        with patch.object(s, "_preempt_request", side_effect=short_release):
            s._workflow_displace([urgent], [old], pool.get_num_free_blocks(), time.monotonic(), 0.05)
        self.assertEqual(old.status, RequestStatus.PREEMPTED)
        self.assertEqual(pool.get_num_free_blocks(), 9)
        self.assertFalse(s._workflow_plan.visible)
        self.assertIsNone(s._workflow_signature)

    def test_active_displacement_preserves_the_high_score_planned_cohort(self):
        from test_policy import MockForecaster

        s = self.scheduler
        s.max_num_active_reqs = s.max_num_running_reqs = 3
        s._workflow_allow_preemption = True
        s.workflow_planner.forecaster = MockForecaster()
        s.add_request(self._ranked_request("old", "old"))
        self.finish_step(s.schedule())
        s.workflow_planner.chains["old"].deadline = time.monotonic() - 1
        s.current_step += s._workflow_plan_cooldown
        s.add_request(self._ranked_request("strong", "strong", prompt=100))
        s.add_request(self._ranked_request("weak", "weak", prompt=10))
        for i in range(3):
            s.add_request(self._ranked_request(f"w{i}", "wide", width=3, member=i, prompt=40))
        step = s.schedule()
        self.assertFalse(step.preempted_req_ids)
        self.assertEqual(set(step.num_scheduled_tokens), {"old", "strong", "weak"})

    def test_wide_hold_does_not_replan_in_unchanged_decode_ticks_after_cooldown(self):
        from dataclasses import replace
        from unittest.mock import patch
        from test_policy import MockForecaster

        s = self.scheduler
        s.max_num_active_reqs = s.max_num_running_reqs = 3
        s._workflow_allow_preemption = False
        s.workflow_planner.forecaster = MockForecaster()
        s.workflow_planner.wide_hold_seconds = 30
        for i in range(2):
            s.add_request(self._ranked_request(f"run{i}", f"run{i}"))
        self.finish_step(s.schedule())
        s.current_step += s._workflow_plan_cooldown
        for i in range(3):
            s.add_request(self._ranked_request(f"w{i}", "wide", width=3, member=i))
        s.workflow_planner.chains["wide"].stage_arrived_at -= 2
        self.finish_step(s.schedule())
        self.assertEqual(s._workflow_plan.wide_target, "wide")
        s.add_request(self._ranked_request("new", "new"))
        self.finish_step(s.schedule())
        s.current_step += s._workflow_plan_cooldown
        with patch.object(s.workflow_planner, "plan", wraps=s.workflow_planner.plan) as plan:
            for _ in range(3):
                self.finish_step(s.schedule())
            plan.assert_not_called()
            s._workflow_plan = replace(s._workflow_plan, refresh_at=0)
            self.finish_step(s.schedule())
            self.assertEqual(plan.call_count, 1)

    def test_late_only_waiting_does_not_replan_every_tick_with_live_running(self):
        from unittest.mock import patch
        from test_policy import MockForecaster

        s = self.scheduler
        s._workflow_allow_preemption = False
        s.workflow_planner.forecaster = MockForecaster()
        s.add_request(self._ranked_request("run", "run"))
        self.finish_step(s.schedule())
        s.add_request(self._ranked_request("late", "late"))
        s.workflow_planner.chains["late"].deadline = time.monotonic() - 1
        s.current_step += s._workflow_plan_cooldown
        with patch.object(s.workflow_planner, "plan", wraps=s.workflow_planner.plan) as plan:
            for _ in range(4):
                step = s.schedule()
                self.assertEqual(set(step.num_scheduled_tokens), {"run"})
                self.finish_step(step)
            self.assertEqual(plan.call_count, 1)

    def test_wide_bank_accumulates_native_slots_without_preemption(self):
        from io import StringIO
        from test_policy import MockForecaster
        from vllm import SamplingParams
        from vllm.v1.request import Request, RequestStatus

        s = self.scheduler
        s.workflow_planner.wide_hold_seconds = 2.0
        s.max_num_active_reqs = s.max_num_running_reqs = 4
        s._workflow_allow_preemption = False
        s.workflow_planner.forecaster = MockForecaster()
        for i in range(3):
            s.add_request(Request(f"plain{i}", [10], SamplingParams(max_tokens=64), None))
        self.finish_step(s.schedule())
        s._workflow_slot_trace = StringIO()
        s.add_request(self._ranked_request("narrow", "narrow", prompt=100))
        for i in range(3):
            s.add_request(self._ranked_request(f"w{i}", "wide", width=3, member=i, prompt=20))
        s.workflow_planner.chains["wide"].stage_arrived_at -= 2
        for slots in (1, 2):
            step = s.schedule()
            self.assertEqual(s._workflow_plan.wide_reserved, slots)
            self.assertNotIn("narrow", step.num_scheduled_tokens)
            self.assertFalse(step.scheduled_new_reqs)
            self.finish_step(step)
            s.finish_requests(f"plain{slots - 1}", RequestStatus.FINISHED_ABORTED)
        step = s.schedule()
        self.assertEqual(s._workflow_plan.wide_admitted, ("w0", "w1", "w2"))
        self.assertEqual({r.req_id for r in step.scheduled_new_reqs}, {"w0", "w1", "w2"})
        self.assertFalse(step.preempted_req_ids)
        trace = [row.split()[1:] for row in s._workflow_slot_trace.getvalue().splitlines()]
        self.assertEqual(trace, [["1", "1"], ["2", "2"], ["0", "0"]])

    def test_wide_bank_is_off_by_default_and_can_be_enabled(self):
        from unittest.mock import patch
        from ours1.v1_scheduler import ChainScheduler

        with patch.dict(os.environ):
            os.environ.pop("OURS1_V1_WIDE_BANK", None)
            off = ChainScheduler(self.cfg, self.cache, self.structured, block_size=16)
            self.assertEqual(off.workflow_planner.wide_hold_seconds, 0)
            os.environ["OURS1_V1_WIDE_BANK"] = "1"
            on = ChainScheduler(self.cfg, self.cache, self.structured, block_size=16)
            self.assertEqual(on.workflow_planner.wide_hold_seconds, 2)

    def test_release_defaults_match_the_audited_atc_final_arm(self):
        from ours1.v1_scheduler import ChainScheduler

        with patch.dict(os.environ, {"OURS1_V1_WIDE_BANK": "0"}):
            os.environ.pop("OURS1_V1_TUNING", None)
            os.environ.pop("OURS1_V1_PREEMPTION", None)
            os.environ.pop("OURS1_V1_FAST_TRACK", None)
            os.environ.pop("OURS1_V1_ABLATION", None)
            default = ChainScheduler(self.cfg, self.cache, self.structured, block_size=16)
            os.environ["OURS1_V1_TUNING"] = "zombie_fast"
            os.environ["OURS1_V1_ABLATION"] = "no_ft_no_preempt"
            winner = ChainScheduler(self.cfg, self.cache, self.structured, block_size=16)
        for s in (default, winner):
            self.assertFalse(s.workflow_planner.fast_track)
            self.assertFalse(s._workflow_allow_preemption)
            self.assertTrue(s.workflow_planner.zombie_only)
            self.assertTrue(s._workflow_full_batch_fast)
            self.assertEqual(s.workflow_planner.wide_hold_seconds, 0)
            self.assertAlmostEqual(s.workflow_planner.handoff_seconds, 0.12)
        self.assertFalse(self.scheduler.workflow_planner.zombie_only)
        self.assertFalse(self.scheduler._workflow_full_batch_fast)

    def test_ablation_environment_changes_only_the_requested_scheduler_setting(self):
        from unittest.mock import patch
        from ours1.v1_policy import ABLATIONS
        from ours1.v1_scheduler import ChainScheduler

        for mode in ("full", *ABLATIONS):
            with self.subTest(mode=mode), patch.dict(os.environ, {
                "OURS1_V1_ABLATION": mode, "OURS1_V1_PREEMPTION": "1", "OURS1_V1_WIDE_BANK": "0",
            }):
                s = ChainScheduler(self.cfg, self.cache, self.structured, block_size=16)
                planner = s.workflow_planner
                self.assertEqual(planner.ablation, mode)
                self.assertEqual(planner.wide_hold_seconds, 0)
                self.assertEqual(planner.handoff_seconds, 0 if mode == "no_handoff" else 0.12)
                self.assertEqual(planner.kv_horizon, 1 if mode == "no_kv_lookahead" else 50)
                self.assertEqual(planner.successor_boost, 1 if mode == "no_successor_boost" else 2)
                self.assertEqual(planner.forecaster.include_future_work, mode not in ("no_future_work", "myopic_stage"))
                self.assertEqual(planner.forecaster.include_future_critical, mode not in ("no_future_critical", "myopic_stage"))
                self.assertEqual(planner.forecaster.include_future_credit, mode not in ("no_future_credit", "myopic_stage"))
                self.assertEqual(planner.stage0_min_probability, 0.0 if mode == "no_median_gate" else 0.5)
                self.assertEqual(s._workflow_stage0_kv_cap_blocks is not None, mode != "no_kv_knee_cap")
                self.assertEqual(bool(planner.forecaster.masked_widths), mode == "masked_topo_50")
                self.assertEqual(s._workflow_allow_preemption, mode not in ("no_preemption", "no_ft_no_preempt"))
                self.assertEqual(s._workflow_plan_cooldown, 0 if mode == "no_plan_cooldown" else 15)
                for _ in range(8):
                    s._workflow_decode_clock.observe(0.025, 2, 2)
                self.assertAlmostEqual(s._workflow_token_seconds(), 0.05 if mode == "fixed_decode" else 0.025)

    def test_scheduler_writes_effective_ablation_receipt_at_initialization(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from ours1 import v1_scheduler

        with TemporaryDirectory() as directory:
            path = Path(directory) / "ENGINE_CONFIG.json"
            with patch.dict(os.environ, {
                "OURS1_V1_ABLATION": "no_preemption", "OURS1_V1_PREEMPTION": "1",
                "OURS1_V1_WIDE_BANK": "0", "OURS1_V1_CONFIG_RECEIPT": str(path),
            }):
                s = v1_scheduler.ChainScheduler(self.cfg, self.cache, self.structured, block_size=16)
            self.assertEqual(json.loads(path.read_text()), dict(
                schema=1, pid=os.getpid(), ablation="no_preemption",
                wide_bank=False, proactive_preemption=False,
                fit_sha256=s.workflow_planner.forecaster.fit_sha256,
                scheduler_sha256=hashlib.sha256(Path(v1_scheduler.__file__).read_bytes()).hexdigest(),
            ))

    def test_vllm_zmq_rejects_long_linux_ipc_path_and_binds_short_one(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import zmq
        from vllm.utils.network_utils import get_open_zmq_ipc_path

        with TemporaryDirectory(prefix="o1_", dir="/tmp") as short:
            long = Path(short) / ("long-" * 20)
            long.mkdir()
            ctx = zmq.Context()
            self.addCleanup(ctx.term)
            sock = ctx.socket(zmq.REP)
            self.addCleanup(sock.close)
            with patch.dict(os.environ, {"VLLM_RPC_BASE_PATH": str(long)}):
                addr = get_open_zmq_ipc_path()
                self.assertGreater(len(addr.removeprefix("ipc://").encode()), 107)
                with self.assertRaises(zmq.ZMQError):
                    sock.bind(addr)
            with patch.dict(os.environ, {"VLLM_RPC_BASE_PATH": short}):
                addr = get_open_zmq_ipc_path()
                self.assertLessEqual(len(addr.removeprefix("ipc://").encode()), 107)
                sock.bind(addr)
                sock.close()


if __name__ == "__main__":
    unittest.main()
