import unittest
from types import SimpleNamespace

from ours1.decode_clock import DecodeProgressClock, HorizonClock
from ours1.strategy import flags, refill_due, spare_candidate, tail_at_risk, tail_pressure, uncertain_finish
from ours1.chain_forecast import StageForecaster


class StrategyTests(unittest.TestCase):
    def test_clock_startup_idle_and_stalls(self):
        clock = HorizonClock()
        for _ in range(90):
            clock.observe(.3, 0, 0)
        self.assertEqual(clock.estimate(), .05)
        for _ in range(96):
            clock.observe(.03, 10, 5)
        self.assertAlmostEqual(clock.estimate(), .06)
        for _ in range(48):
            clock.observe(.03, 10, 0)
        self.assertEqual(clock.estimate(), .75)

    def test_clock_tracks_shifts(self):
        short = DecodeProgressClock()
        long = HorizonClock()
        for cost in [.04] * 250 + [.08] * 48:
            for clock in (short, long):
                clock.observe(cost, 10, 10)
        self.assertLess(long.estimate(), short.estimate())
        self.assertGreater(long.estimate(), .067)
        for _ in range(1500):
            long.observe(.08, 10, 10)
        self.assertAlmostEqual(long.estimate(), .08, places=4)

    def test_tail_control(self):
        self.assertFalse(tail_pressure(100, 60, 128))
        self.assertFalse(tail_pressure(124, 4, 128))
        self.assertTrue(tail_pressure(128, 1, 128))
        self.assertFalse(tail_at_risk(None))
        self.assertFalse(tail_at_risk(SimpleNamespace(probability=.3, credit_per_weighted_token=.2)))
        self.assertFalse(tail_at_risk(SimpleNamespace(probability=.1, credit_per_weighted_token=.9)))
        self.assertTrue(tail_at_risk(SimpleNamespace(probability=.1, credit_per_weighted_token=.3)))

    def test_conditional_tail(self):
        request = SimpleNamespace(generated=160, prompt=100, max_tokens=1024)
        forecaster = StageForecaster()
        forecaster._single_tiers = lambda *args: [([], [80]*40 + [180]*2 + [500]*30)]
        prediction = forecaster.continuation("test", request, 6, .06, {})
        self.assertEqual(prediction.donors, 32)
        self.assertEqual(prediction.probability, 2/32)
        self.assertTrue(tail_at_risk(prediction))
        self.assertIsNone(forecaster.continuation("test", request, 1, .06, {}))
        request.generated = 501
        self.assertIsNone(forecaster.continuation("test", request, 6, .06, {}))

    def test_refill_respects_pressure_and_new_work(self):
        self.assertTrue(refill_due(8, .06, 3, True))
        self.assertFalse(refill_due(8, .06, 3, False))
        self.assertFalse(refill_due(7, .06, 3, True))
        self.assertFalse(refill_due(8, .09, 3, True))
        self.assertFalse(refill_due(8, .06, 2, True))

    def test_admission_margin(self):
        self.assertFalse(uncertain_finish(dict(donors=0, probability=.5)))
        self.assertFalse(uncertain_finish(dict(donors=64, probability=.49)))
        self.assertTrue(uncertain_finish(dict(donors=64, probability=.55)))
        self.assertFalse(uncertain_finish(dict(donors=64, probability=.5625)))
        self.assertFalse(uncertain_finish(dict(donors=256, probability=.55)))
        self.assertFalse(uncertain_finish(dict(donors=64, probability=.5, supported=False)))

    def test_flags(self):
        self.assertEqual(flags(""), "")
        with self.assertRaises(ValueError):
            flags("X")

    def pick(self, kind=1, slots=8, capacity=4, seconds=.07, **kwargs):
        row = dict(stage=0, members=["one"], probability=.4, score=2, reservation_blocks=4)
        row.update(kwargs)
        bindings = {"one": (SimpleNamespace(request_type=kind), None)}
        return spare_candidate([row], bindings, slots, capacity, seconds)

    def test_fill(self):
        self.assertEqual(self.pick()["members"], ["one"])
        for args in [dict(kind=0), dict(kind=2), dict(stage=1), dict(slots=7),
                     dict(capacity=3), dict(seconds=.09), dict(probability=.5),
                     dict(probability=.29), dict(members=["one", "two"])]:
            with self.subTest(args=args):
                self.assertIsNone(self.pick(**args))


if __name__ == "__main__":
    unittest.main()
