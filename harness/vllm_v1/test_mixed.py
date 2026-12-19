"""CPU regression tests for mixed SLO forecasting, V0 lifecycle and replay."""
import asyncio
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from ours1.chain_forecast import StageForecaster
from ours1.v1_policy import Member, RequestView, WorkflowPlanner, waiting_deadline
from replay_http import Stream, build_payload, recorded_requests, replay, summarize

HARNESS = Path(__file__).resolve().parents[1]
WALL = 1_800_000_000
NOW = 500
DONOR = dict(id="single", domain="single", source="lmsys_disjoint_fit_v1",
             stages=[dict(inputs=[256], outputs=[192])])


def latency(rid):
    stage = [[dict(prompt="a", generation_cap=1056, output_tokens=41)]]
    payload = build_payload("model", rid, stage, "single", 0, 0, WALL + 85,
                            ttft_slo=0.8, tbt_slo=0.08, ttft_deadline=WALL + 0.8)
    return Member.parse(payload["vllm_xargs"]["ours1"])


class MixedPolicyTests(unittest.TestCase):
    def setUp(self):
        fit = StageForecaster(dict(records=[DONOR]), urgency_lambda=0.5)
        self.planner = WorkflowPlanner(fit)
        self.req = RequestView("a", 256, 0, 0, 1056, WALL)
        self.planner.register("a", latency("a"), now=NOW + 0.2, wall_now=WALL + 0.2)

    def plan(self, views, elapsed, **kwargs):
        return self.planner.plan(views, [], slots=1, free_blocks=1024, block_size=16,
                                 now=NOW + elapsed, token_seconds=0.05, **kwargs)

    def test_absolute_ttft_and_legacy_fallback(self):
        member, chain = self.planner.bindings["a"]
        self.assertAlmostEqual(waiting_deadline(member, chain), NOW + 0.8, places=5)
        legacy = replace(member, chain_id="b", ttft_deadline_unix_s=None)
        self.planner.register("b", legacy, now=NOW + 0.2, wall_now=WALL + 0.2)
        self.assertAlmostEqual(waiting_deadline(*self.planner.bindings["b"]), NOW + 1)
        self.assertEqual(self.plan([self.req], 0.6).visible, ("a",))
        self.assertEqual(self.plan([self.req], 0.75).visible, ())
        self.assertFalse(self.plan([self.req], 0.85).drain_all)

    def test_standby_and_idle_fallback_respect_prefill(self):
        self.planner.register("b", latency("b"), now=NOW, wall_now=WALL)
        requests = [self.req, replace(self.req, request_id="b")]
        plan = self.plan(requests, 0.3)
        self.assertEqual(len(plan.visible), 1)
        cached, = self.planner.standby
        pending = [r for r in requests if r.request_id in cached.members]
        candidate = (cached.chain_id, *self.planner.bindings[pending[0].request_id], pending, 1)
        self.assertTrue(self.planner._cached_fits(cached, candidate, NOW + 0.4, 0.05))
        self.assertFalse(self.planner._cached_fits(cached, candidate, NOW + 0.75, 0.05))
        refill = self.plan(pending, 0.4, reuse_standby=True, allow_fit=False)
        self.assertEqual(refill.standby_refill, cached.members)
        self.assertEqual(self.plan(pending, 0.75, reuse_standby=True, allow_fit=False).visible, ())

    def test_recompute_no_longer_checks_ttft(self):
        resumed = replace(self.req, generated=8)
        self.assertEqual(self.plan([resumed], 5).visible, ("a",))
        self.assertAlmostEqual(waiting_deadline(*self.planner.bindings["a"], 8), NOW + 85)

    def test_urgency_scales_with_remaining_slack(self):
        member, chain = self.planner.bindings["a"]

        def score(t, req):
            return self.planner._estimate_goal("a", member, chain, [req], NOW + t, 0.035)

        early = score(0.25, self.req)
        late = score(0.65, self.req)
        self.assertGreater(late["score"], early["score"])
        self.assertLess(late["score"], 1.5 * early["score"])
        self.assertEqual(score(0.76, self.req)["probability"], 0)
        self.assertEqual(score(1, replace(self.req, generated=1))["urgency_loss_tokens"], 0)

    def test_bos_matches_serving_and_legacy_bank_is_not_mutated(self):
        tokenizer = Mock(bos_token="<bos>")
        tokenizer.apply_chat_template.return_value = "<bos>prompt"
        tokenizer.encode.return_value = [1, 2, 3]
        rows, _ = dataset.deduplicate_lmsys([dict(prompt="a", output_len=8)], tokenizer)
        tokenizer.encode.assert_called_once_with("prompt", add_special_tokens=True)
        self.assertEqual(dataset.to_fit_single_record(rows[0])["stages"][0]["inputs"], [3])
        model = dict(records=[DONOR], schema="ours1_fit_mixed_v1", model_key="llama8")
        legacy = StageForecaster(model)
        self.assertEqual(legacy.fork().records[0]["stages"][0]["inputs"], [257])
        model["single_inputs_include_special_tokens"] = True
        self.assertEqual(StageForecaster(model).records[0]["stages"][0]["inputs"], [256])


class NativeQueues:
    """Minimal V0 queue contract. Native scheduling must never see a finished group."""

    def __init__(self, *args, output_proc_callback, **kwargs):
        self.running, self.waiting, self.swapped = deque(), deque(), deque()
        self._async_stopped = []
        self.output_proc_callback = output_proc_callback
        self.use_async_output_proc = output_proc_callback is not None
        self.block_manager = NS(num_total_gpu_blocks=1000, get_num_free_gpu_blocks=lambda: 1000)
        self.released = []

    def add_seq_group(self, sg):
        self.waiting.append(sg)

    def _free_finished_seq_group(self, sg):
        if sg.is_finished():
            self.released.append(sg.request_id)

    def free_finished_seq_groups(self):
        for sg in list(self.running):
            self._free_finished_seq_group(sg)
            if sg.is_finished():
                self.running.remove(sg)

    def abort_seq_group(self, ids):
        for queue in (self.running, self.waiting, self.swapped):
            for sg in list(queue):
                if sg.request_id in ids:
                    queue.remove(sg)
                    sg.seq.status = "abort"
                    self.released.append(sg.request_id)

    def schedule(self):
        assert all(not sg.is_finished() for sg in self.running)
        self.visible = [sg.request_id for sg in self.waiting]
        return [], NS(scheduled_seq_groups=[], ignored_seq_groups=[])


with patch.object(sys, "path", [str(HARNESS), str(HARNESS / "vllm_v0_vanilla"), *sys.path]), \
     patch.dict(sys.modules, {
         "vllm.core.scheduler": NS(Scheduler=NativeQueues),
         "vllm.core.block.cpu_gpu_block_allocator": NS(NullBlock=type("NullBlock", (), {})),
         "vllm.sequence": NS(SequenceStatus=NS(FINISHED_STOPPED="stop", FINISHED_LENGTH_CAPPED="length")),
     }):
    import build_mixed_llm_dataset as dataset
    import v0_scheduler as adapter
    import v0_entry
    import run_v0_vanilla as launcher


class SchedulerFixture(unittest.TestCase):
    def setUp(self):
        fit = StageForecaster(dict(records=[DONOR]))
        with patch.object(adapter.V0ChainScheduler, "_init_fit_path", "mock"), \
             patch.object(adapter.V0ChainScheduler, "_init_ablation", "plus_a"), \
             patch.object(StageForecaster, "load", return_value=fit):
            self.scheduler = adapter.V0ChainScheduler(
                NS(max_num_seqs=8), NS(block_size=16), None, output_proc_callback=Mock())
        self.addCleanup(adapter.SEQ_TARGET.clear)
        self.addCleanup(adapter.REQUEST_XARGS.clear)

    def add(self, rid, state, generated=0, computed=0, ordinary=False, request_type=None):
        seq = NS(seq_id=rid, status=state, generated=generated, get_prompt_len=lambda: 256,
                 data=NS(get_num_computed_tokens=lambda: computed))
        seq.is_finished = lambda: seq.status in ('length', 'abort')
        seq.get_output_len = lambda: seq.generated
        sg = NS(request_id=rid, seq=seq, get_seqs=lambda: [seq], arrival_time=WALL,
                metrics=NS(first_token_time=WALL + 0.4 if generated else None),
                sampling_params=NS(max_tokens=1056), is_prefill=lambda: not seq.generated,
                is_finished=lambda: seq.status in ("length", "abort"))
        if not ordinary:
            metadata = dict(chain_id=rid, domain="single", stage_widths=[1], stage=0, member=0,
                            deadline_unix_s=WALL + 85, ttft_slo_s=0.8, tbt_slo_s=0.08,
                            ttft_deadline_unix_s=WALL + 0.8)
            if request_type is not None:
                metadata["request_type"] = request_type
                if request_type != 0:
                    for key in ("ttft_slo_s", "tbt_slo_s", "ttft_deadline_unix_s"):
                        del metadata[key]
                    metadata["deadline_unix_s"] = WALL + 5.25
            adapter.REQUEST_XARGS[rid] = dict(ours1=metadata, ours1_replay_target=900)
        with patch.object(adapter.time, "monotonic", return_value=NOW), \
             patch.object(adapter.time, "time", return_value=WALL):
            self.scheduler.add_seq_group(sg)
        if state != "waiting":
            self.scheduler.waiting.remove(sg)
            getattr(self.scheduler, state).append(sg)
            self.scheduler._workflow_dispatched.add(rid)
        return sg

    def step(self, elapsed):
        with patch.object(adapter.time, "monotonic", return_value=NOW + elapsed):
            self.scheduler.schedule()


class LifecycleTests(SchedulerFixture):
    def test_callback_finishes_at_deadline_and_next_group_still_flushes(self):
        s = self.scheduler
        groups = {rid: self.add(rid, "running", generated=41) for rid in ("a", "b")}

        def finish(request_id):
            groups[request_id].seq.status = "length"

        s.output_proc_callback.side_effect = finish
        self.step(86)
        self.assertEqual(s.released, ["a", "b"])
        self.assertFalse(s.running or s.expired_groups or adapter.SEQ_TARGET)
        self.assertFalse(s.workflow_planner.bindings or s.workflow_planner.chains)

    def test_callback_cancellation_is_not_double_freed(self):
        self.add("a", "running", generated=10)
        s = self.scheduler
        s.output_proc_callback.side_effect = s.abort_seq_group
        self.step(86)
        self.assertEqual(s.released, ["a"])
        self.assertFalse(s.expired_groups)

    def test_waiting_running_swapped_expire_and_release_once(self):
        self.add("a", "waiting")
        self.add("b", "running", computed=100)
        self.add("c", "swapped", generated=3)
        self.add("d", "running", generated=5)
        self.step(86)
        self.step(87)
        s = self.scheduler
        self.assertCountEqual(s.released, ["a", "b", "c", "d"])
        self.assertFalse(s.waiting or s.running or s.swapped or s._workflow_dispatched)
        self.assertFalse(s.workflow_planner.bindings or s.workflow_planner.chains or adapter.SEQ_TARGET)
        receipts = {g.request_id: (reason, count) for g, reason, count in s.expired_groups}
        self.assertEqual(receipts["a"], ("expired_waiting", 0))
        self.assertEqual(receipts["b"], ("expired_running", 100))
        self.assertEqual(receipts["c"], ("expired_running", 256))
        self.assertEqual(receipts["d"], ("expired_running", 256))

    def test_ttft_during_chunked_prefill_and_ordinary_traffic(self):
        self.add("a", "running", computed=128)
        self.add("b", "waiting")
        self.add("ordinary", "waiting", ordinary=True)
        self.add("resumed", "waiting", generated=7)
        self.step(1)
        self.assertCountEqual(self.scheduler.released, ["a", "b"])
        self.assertCountEqual(self.scheduler.visible, ["ordinary", "resumed"])

    def test_pending_plan_cannot_dispatch_stale_latency(self):
        self.add("late", "waiting")
        with patch.object(adapter.time, "monotonic", return_value=NOW + 0.75):
            self.scheduler._schedule_visible_waiting(("late",), 0.05)
        self.assertEqual(self.scheduler.visible, [])

    def test_async_sample_not_yet_delivered_and_recomputed_first_token(self):
        pending = self.add("pending", "running", generated=1)
        pending.metrics.first_token_time = None
        self.add("resumed", "waiting", generated=1)
        self.step(1)
        self.assertEqual(self.scheduler.released, ["pending"])
        self.assertEqual(self.scheduler.visible, ["resumed"])

    def test_late_first_receipt_cannot_keep_decoding(self):
        late = self.add("late", "running", generated=2)
        late.metrics.first_token_time = WALL + 0.9
        self.step(1)
        self.assertEqual(self.scheduler.released, ["late"])
        self.assertEqual(self.scheduler.expired_groups[0][1], "expired_running")

    def test_native_preemption_completion_retires_side_tables(self):
        sg = self.add("done", "running", generated=41)
        self.scheduler.running.remove(sg)
        sg.seq.status = "length"
        self.scheduler._free_finished_seq_group(sg)
        self.assertFalse(adapter.SEQ_TARGET or self.scheduler.workflow_planner.bindings)

    def test_terminal_rpc_sent_once(self):
        self.add("a", "waiting")
        self.step(1)
        mp = Mock(engine=NS(scheduler=[self.scheduler], seq_id_to_seq_group={}))
        factory = Mock()
        factory.create.return_value = NS(finished=True, outputs=[NS()])
        v0_entry._send_expired_outputs(mp, factory)
        v0_entry._send_expired_outputs(mp, factory)
        mp._send_outputs.assert_called_once()
        result, = mp._send_outputs.call_args.args[0]
        self.assertEqual(result.outputs[0].stop_reason, "expired_waiting")
        self.assertEqual(result.computed_prompt_tokens, 0)


class AccountingTests(unittest.TestCase):
    @staticmethod
    async def events(reason, computed, generated):
        async def outputs():
            if generated:
                token = NS(index=0, token_ids=[9], text="x", finish_reason=None, stop_reason=None)
                yield 0, NS(prompt_token_ids=[1, 2, 3], outputs=[token])
            abort = NS(index=0, token_ids=[], text="", finish_reason="abort", stop_reason=reason)
            yield 0, NS(prompt_token_ids=None if generated else [1, 2, 3],
                        computed_prompt_tokens=computed, outputs=[abort])

        async for event in v0_entry.stream_generator_hook(
            None, NS(n=1), outputs(), "rid", 0, "model", 1, None, None
        ):
            yield event.encode()

    def test_empty_and_partial_terminal_streams(self):
        async def run(reason, computed, generated):
            row = dict(target=8, finish_reason=None)
            stream = Stream(row)
            async for event in self.events(reason, computed, generated):
                stream.feed(event, 1.0)
            self.assertFalse(stream.finalize())
            self.assertEqual(row["policy_outcome"], reason)
            self.assertEqual(row["prompt_tokens"], computed)
            self.assertEqual(row["output_tokens"], generated)

        asyncio.run(run("expired_waiting", 0, 0))
        asyncio.run(run("expired_running", 2, 0))
        asyncio.run(run("expired_running", 3, 1))
        asyncio.run(run("early_stop_low_value", 3, 1))
        asyncio.run(run("early_stop_competition", 3, 1))
        with self.assertRaisesRegex(ValueError, "invalid policy"):
            asyncio.run(run("early_stop_low_value", 0, 0))
        with self.assertRaisesRegex(ValueError, "invalid policy"):
            asyncio.run(run("expired_waiting", 3, 1))
        with self.assertRaisesRegex(ValueError, "invalid policy"):
            asyncio.run(run("unexpected", 3, 1))

    def test_early_stop_is_zero_credit_but_charges_all_observed_work(self):
        row = dict(prompt_tokens=256, output_tokens=64, policy_outcome="early_stop_competition")
        root = dict(phase="main", collection_id=1, status="TERMINATED", end=3,
                    request_type=1, deadline=8, stages=[[row]], topology=[1], domain="single")
        manifest = dict(window_seconds=10, roots=[1], smoke=False, accounting_version=2)
        totals = summarize(manifest, [root], 10)["metrics"]["type:throughput"]
        self.assertEqual(totals["credit"], 0)
        self.assertEqual(totals["complete"], 0)
        self.assertEqual(totals["leakage"], 1)
        self.assertEqual(totals["outcomes"]["early_stop_competition"]["weighted_tokens"], 768)
        with self.assertRaisesRegex(ValueError, "invalid early-stop"):
            summarize(manifest, [dict(root, request_type=2)], 10)

    def test_cutoff_preserves_partial_work(self):
        row = dict(target=8, finish_reason=None)
        stream = Stream(row)
        choice = dict(index=0, token_ids=[10], prompt_token_ids=[2, 3, 4])
        stream.feed(b"data: " + json.dumps(dict(choices=[choice])).encode(), 1.0)
        self.assertEqual((row["prompt_tokens"], row["output_tokens"]), (3, 1))

    def test_breakdown_preserves_total_and_distinguishes_cutoff(self):
        cases = ["timely", "slo_miss", "window_cutoff", "expired_at_cutoff",
                 "expired_running", "expired_waiting", "engine_abort", "admission_drop"]
        roots = []
        for i, reason in enumerate(cases):
            row = dict(prompt_tokens=3, output_tokens=1)
            status = "COMPLETE" if i < 2 else "CENSORED"
            if i >= 4:
                status = "TERMINATED"
                row["policy_outcome"] = reason
            roots.append(dict(phase="main", collection_id=i, status=status, end=1 if i == 0 else 3,
                              deadline=12 if i == 2 else 2, stages=[[row]], topology=[1], domain="single"))
        manifest = dict(window_seconds=10, roots=list(range(len(cases))), smoke=False)
        manifest["accounting_version"] = 2
        totals = summarize(manifest, roots, 10)["metrics"]["all"]
        self.assertEqual(set(totals["outcomes"]), set(cases))
        self.assertEqual(totals["weighted_tokens"], 88)
        self.assertEqual(totals["leakage"], 7 / 8)
        self.assertEqual(totals["credit"], 11)
        self.assertEqual(sum(v["roots"] for v in totals["outcomes"].values()), 8)

    def test_replay_terminates_before_next_stage_and_audits(self):
        # Exercise the normal replay path with deterministic SSE, no sockets.
        from contextlib import nullcontext
        response = NS(status=200, content=self.events("expired_running", 3, 1))
        post = Mock(return_value=nullcontext(response))
        http = NS(ClientSession=lambda **kwargs: nullcontext(NS(post=post)),
                  ClientTimeout=Mock(), TCPConnector=Mock())
        job = dict(collection_id=1, task_id="one", domain="test", stage_widths=[1, 1],
                   received_slo=[2, 0.1, 20], request_type=2, arrival_offset_seconds=0)
        entry = dict(prompt="test", prompt_sha256="sha", output_tokens=20, generation_cap=64)
        manifest = dict(seed=42, accounting_version=2, roots=[1], warmup_roots=[],
                        window_seconds=0.05, smoke=False)
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {"aiohttp": http}):
            result = asyncio.run(replay("test", "model", [(job, [[entry], [entry]])],
                                        [], manifest, Path(folder)))
            roots = json.loads((Path(folder) / "ROOTS.json").read_text())
            start = json.loads((Path(folder) / "START.json").read_text())
        self.assertEqual(post.call_count, 1)
        self.assertEqual(roots[0]["status"], "TERMINATED")
        attempted, finished = recorded_requests(roots, start)
        self.assertEqual(len(attempted), 1)
        self.assertFalse(finished)
        totals = result["metrics"]["all"]
        self.assertEqual(totals["outcomes"]["expired_running"]["weighted_tokens"], 11)
        self.assertEqual(totals["credit"], 0)


def bank(lengths):
    return dict(records=[
        dict(id=f"sample-{i:04}", domain="single",
             stages=[dict(inputs=[256], outputs=[length])])
        for i, length in enumerate(lengths)
    ])


class ThroughputForecastTests(unittest.TestCase):
    request = RequestView("t", 256, 64, 319, 1056, WALL)

    def test_explicit_type_and_no_replay_length_in_metadata(self):
        for target in (80, 900):
            stages = [[dict(prompt="a", generation_cap=1056, output_tokens=target)]]
            payload = build_payload("model", "t", stages, "single", 0, 0, WALL + 8,
                                    request_type=1)
            metadata = json.loads(payload["vllm_xargs"]["ours1"])
            self.assertEqual(Member.parse(metadata).request_type, 1)
            self.assertNotIn("output_tokens", metadata)
            self.assertNotIn("ours1_replay_target", metadata)
        with self.assertRaises(ValueError):
            Member.parse(dict(metadata, stage_widths=[2]))
        with self.assertRaises(ValueError):
            Member.parse(dict(metadata, request_type=0))

    def test_expansion_only_for_uncertain_throughput_and_cache_isolation(self):
        fit = StageForecaster(bank([80] * 16 + [640] * 48), adaptive_throughput=True)
        planner = WorkflowPlanner(fit)
        req = replace(self.request, generated=0, computed=0)

        def estimate(rid, request_type, slack):
            member = Member(rid, "single", (1,), 0, 0, WALL + slack, request_type=request_type)
            planner.register(rid, member, now=NOW, wall_now=WALL)
            return planner._estimate_goal(rid, member, planner.chains[rid],
                                          [replace(req, request_id=rid)], NOW, 0.05)

        self.assertEqual(estimate("short", 1, 8)["probability"], 0.25)
        self.assertEqual(estimate("workflow", 2, 8)["probability"], 0.5)
        self.assertEqual(estimate("loose", 1, 60)["donors"], 32)
        self.assertEqual(estimate("again", 1, 8)["donors"], 64)
        self.assertTrue(fit.fork().adaptive_throughput)

    def test_conditioning_expands_from_32_to_64_128_and_global(self):
        for size in (32, 64, 128, 256):
            with self.subTest(size=size):
                lengths = [64] * (size // 2) + [100] * (256 - size // 2)
                if size == 32:
                    lengths = [100] * 256
                fit = StageForecaster(bank(lengths), adaptive_throughput=True)
                cache = {}
                rows, values = fit._single_distribution("single", 256, 1056, 64, 100, cache)
                self.assertEqual(len(rows), size)
                self.assertEqual(set(values), {100})
                self.assertEqual(fit.continuation("single", self.request, 5, 0.05, cache).probability, 1)

    def test_sparse_tail_and_small_remaining_budget_abstain(self):
        for survivors in (0, 1, 23):
            fit = StageForecaster(bank([64] * 32 + [100] * survivors), adaptive_throughput=True)
            self.assertIsNone(fit.continuation("single", self.request, 5, 0.05, {}))
        fit = StageForecaster(bank([100] * 32))
        self.assertIsNone(fit.continuation("single", self.request, 1, 0.05, {}))

    def test_credit_includes_prefix_but_cost_only_charges_future_work(self):
        model = bank([64] * 8 + [96] * 12 + [640] * 12)
        fit = StageForecaster(model, kv_bw_crossover=1000)
        value = fit.continuation("single", self.request, 5, 0.05, {})
        self.assertEqual(value.donors, 24)
        self.assertEqual(value.probability, 0.5)
        self.assertAlmostEqual(value.credit_per_weighted_token, 1024 / (8 * (32 + 100)))
        self.assertAlmostEqual(value.credit_per_work, 1024 / (32 * 1.336 + 100 * 1.37))

    def test_public_cap_and_nonadaptive_bank(self):
        fit = StageForecaster(bank([32] * 32 + [500] * 32))
        self.assertIsNone(fit.continuation("single", self.request, 5, 0.05, {}))
        fit = StageForecaster(fit.model, adaptive_throughput=True)
        req = replace(self.request, max_tokens=100)
        self.assertEqual(fit.continuation("single", req, 5, 0.05, {}).probability, 1)


class V3SchedulerTests(SchedulerFixture):
    def configure(self, mode="abc", slots=1, **params):
        config = dict(mode=mode, **params)
        model = bank(([96] * 4 + [640] * 28) * 2)
        def load_fit(path, **kwargs):
            return StageForecaster(model, **kwargs)

        with patch.object(adapter.V0ChainScheduler, "_init_fit_path", "unused"), \
             patch.object(adapter.V0ChainScheduler, "_init_v3", config), \
             patch.object(adapter.V0ChainScheduler, "_derive_kv_bw_params", return_value=(957, 32000, "test")), \
             patch.object(StageForecaster, "load", side_effect=load_fit):
            self.scheduler = adapter.V0ChainScheduler(
                NS(max_num_seqs=slots), NS(block_size=16), None, output_proc_callback=Mock())
        self.scheduler.block_manager.get_block_table = lambda seq: list(range(20))
        return self.scheduler

    def test_ablations_and_unchanged_knee(self):
        for mode in ("off", "a", "b", "ab", "bc", "abc"):
            with self.subTest(mode=mode):
                s = self.configure(mode)
                self.assertEqual(s.workflow_planner.forecaster.adaptive_throughput, "a" in mode)
                self.assertEqual(s.recheck_throughput, "b" in mode)
                self.assertEqual(s.require_replacement, "c" in mode)
                self.assertEqual(s._workflow_stage0_kv_cap_blocks, 1000)
                self.assertEqual(s.kv_bw_crossover, 957)
                self.add("t", "running", generated=64, request_type=1)
                self.step(0.25)
                self.assertEqual(bool(s.released), mode in ("b", "ab"))

    def test_bad_config_rejected(self):
        for config in [dict(mode="ac"), dict(interval=0), dict(threshold=float("nan")), dict(margin=0.5)]:
            with self.assertRaises(ValueError):
                self.configure(**config)
        args = NS(mode="native_v0", v3="abc", v3_threshold=0.45, v3_interval=64, v3_margin=1.25)
        with self.assertRaises(ValueError):
            launcher.v3_options(args)

    def test_recheck_once_per_checkpoint(self):
        s = self.configure("ab", interval=32, threshold=0.001)
        sg = self.add("t", "running", generated=31, request_type=1)
        fit = s.workflow_planner.forecaster
        with patch.object(fit, "continuation", wraps=fit.continuation) as evaluate:
            for n in [31, 32, 32, 33, 63, 64]:
                sg.seq.generated = n
                self.step(0.25)
            self.assertEqual(evaluate.call_count, 2)
        self.assertFalse(s.released)

    def test_latency_workflow_and_legacy_untouched(self):
        s = self.configure("ab", slots=3)
        for rid, kind in [("latency", 0), ("workflow", 2), ("legacy", None)]:
            self.add(rid, "running", generated=64, request_type=kind)
        self.step(0.25)
        self.assertFalse(s.released)
        self.assertTrue(all(not c.last_recheck for c in s.workflow_planner.chains.values()))

    def test_replacement_requires_contention_and_fits_knee(self):
        for knee, should_stop in [(1000, False), (19, False), (20, True)]:
            with self.subTest(knee=knee):
                s = self.configure(slots=2)
                s._workflow_stage0_kv_cap_blocks = knee
                self.add("t", "running", generated=64, request_type=1)
                self.add("next", "waiting", request_type=0)
                self.step(0.25)
                self.assertEqual(bool(s.released), should_stop)
                if should_stop:
                    self.assertEqual(s.expired_groups[0][1], "early_stop_competition")
                    self.assertEqual(s.visible, ["next"])
                    self.assertNotIn("t", s.workflow_planner.bindings)
                    self.assertNotIn("t", adapter.SEQ_TARGET)

    def test_infeasible_or_low_gain_waiter_cannot_trigger_replacement(self):
        for kind, margin in [(1, 1.25), (0, 100)]:
            s = self.configure(margin=margin)
            self.add("t", "running", generated=64, request_type=1)
            self.add("next", "waiting", request_type=kind)
            self.step(0.25)
            self.assertFalse(s.released)

    def test_only_one_stop_for_one_slot_and_finish_race(self):
        for finished in (False, True):
            s = self.configure(slots=2)
            first = self.add("a", "running", generated=64, request_type=1)
            self.add("b", "running", generated=64, request_type=1)
            self.add("next", "waiting", request_type=0)
            if finished:
                s.output_proc_callback.side_effect = lambda request_id: setattr(first.seq, "status", "length")
            self.step(0.25)
            self.assertEqual(s.released, ["a"])
            self.assertEqual(len(s.expired_groups), int(not finished))
            self.assertEqual(s.visible, ["next"])

    def test_hard_deadline_has_priority(self):
        s = self.configure("abc")
        self.add("t", "running", generated=64, request_type=1)
        self.step(6)
        self.assertEqual(s.expired_groups[0][1], "expired_running")

    def test_reserved_handoff_and_physical_kv_are_respected(self):
        for constraint in ("handoff", "physical", "swapped"):
            with self.subTest(constraint=constraint):
                s = self.configure()
                self.add("t", "running", generated=64, request_type=1)
                self.add("next", "waiting", request_type=0)
                if constraint == "handoff":
                    planner = s.workflow_planner
                    planner.register("wf", Member("wf", "single", (1, 1), 0, 0, WALL + 60),
                                     now=NOW, wall_now=WALL)
                    planner.chains["wf"].handoff = (1, NOW + 0.5)
                    planner._active_handoffs.add("wf")
                elif constraint == "physical":
                    s.block_manager.get_num_free_gpu_blocks = lambda: 0
                    s.block_manager.get_block_table = lambda seq: [1]
                else:
                    self.add("other", "swapped", generated=32, request_type=1)
                self.step(0.25)
                self.assertFalse(s.released)

    def test_early_stop_async_cancellation_emits_no_duplicate_terminal(self):
        s = self.configure("ab")
        self.add("t", "running", generated=64, request_type=1)
        s.output_proc_callback.side_effect = s.abort_seq_group
        self.step(0.25)
        self.assertEqual(s.released, ["t"])
        self.assertFalse(s.expired_groups)

    def test_oracle_target_is_not_used_for_recheck(self):
        for target in (65, 1025):
            s = self.configure("ab")
            self.add("t", "running", generated=64, request_type=1)
            adapter.SEQ_TARGET["t"] = target
            self.step(0.25)
            self.assertEqual(s.expired_groups[0][1], "early_stop_low_value")
