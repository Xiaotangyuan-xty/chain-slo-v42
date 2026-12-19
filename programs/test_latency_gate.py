import unittest

from ours1.chain_forecast import StageForecaster
from ours1.v1_policy import Member, RequestView, WorkflowPlanner


class LatencyGateTests(unittest.TestCase):
    def setUp(self):
        record = dict(id="latency-donor", domain="lmsys_single",
                      stages=[dict(inputs=[0], outputs=[32])])
        self.forecasters = [StageForecaster(dict(records=[record]), domain_agnostic=True,
                                            latency_tbt_gate=enabled)
                            for enabled in (True, False)]
        self.member = Member(chain_id="latency", domain="lmsys_single", widths=(1,), stage=0,
                             member=0, deadline_unix_s=100.0, generation_caps=(32,),
                             ttft_slo_s=2.0, tbt_slo_s=.08, request_type=0)
        self.view = RequestView("latency", 0, 0, 0, 32, 0.0)

    def estimate(self, forecaster, seconds, ttft=2.0):
        member = self.member if ttft == 2.0 else Member(
            chain_id="latency", domain="lmsys_single", widths=(1,), stage=0, member=0,
            deadline_unix_s=100.0, generation_caps=(32,), ttft_slo_s=ttft,
            tbt_slo_s=.08, request_type=0)
        meta = dict(request_type=0, chain_domain="lmsys_single", stages=1, widths=(1,),
                    observed={}, neighbor_cache={}, generation_caps=(32,),
                    ttft_slo_s=ttft, tbt_slo_s=.08, elapsed_s=0.0)
        return forecaster.estimate(meta, 0, [self.view.forecast_view(0, 32)], 32.0, seconds)

    def test_boundary_and_per_request_threshold(self):
        clock, disabled = self.forecasters
        self.assertEqual(self.estimate(clock, .079)["probability"], 1)
        self.assertEqual(self.estimate(clock, .080)["probability"], 1)
        self.assertEqual(self.estimate(clock, .081)["probability"], 0)
        self.assertEqual(self.estimate(disabled, .081)["probability"], 1)
        self.assertFalse(disabled.fork().latency_tbt_gate)

    def test_both_gates_change_together_and_keep_ttft(self):
        clock, disabled = self.forecasters
        planners = [WorkflowPlanner(forecaster) for forecaster in self.forecasters]
        for planner in planners:
            planner.register("latency", self.member, now=0.0, wall_now=0.0)
            chain = planner.chains["latency"]
            self.assertEqual(planner.latency_fits(self.member, chain, self.view, 0.0, .081),
                             not planner.forecaster.latency_tbt_gate)
            short = Member(chain_id="short", domain="lmsys_single", widths=(1,), stage=0,
                           member=0, deadline_unix_s=100.0, generation_caps=(32,),
                           ttft_slo_s=.01, tbt_slo_s=.08, request_type=0)
            planner.register("short", short, now=0.0, wall_now=0.0)
            self.assertFalse(planner.latency_fits(
                short, planner.chains["short"], RequestView("short", 0, 0, 0, 32, 0.0), 0.0, .081))
        self.assertEqual(self.estimate(disabled, .081, ttft=.01)["probability"], 0)
        self.assertEqual(self.estimate(clock, .08, ttft=.079)["probability"], 0)


if __name__ == "__main__":
    unittest.main()
