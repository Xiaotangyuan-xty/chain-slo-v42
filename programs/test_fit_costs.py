import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ours1.chain_forecast import StageForecaster, COST_BOUNDS


class CostTests(unittest.TestCase):
    def setUp(self):
        self.costs = dict(zip(COST_BOUNDS, (384, 6, 10, 1.16)))

    def test_costs_do_not_change_donors_or_frozen_hash(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "bank.json"
            source.write_text(json.dumps({"records": [], "neighbors": 8}))
            default = StageForecaster.load(source)
            calibrated = StageForecaster.load(source, costs=self.costs)
            self.assertEqual(default.fit_sha256, calibrated.fit_sha256)
            self.assertEqual(default.prefill_unit, 256)
            self.assertEqual(calibrated.records, default.records)
            self.assertEqual(calibrated.k, 8)
            for fit in (calibrated, calibrated.fork()):
                self.assertEqual(fit.first_token_seconds(384, .05), .1)
                self.assertEqual((fit.gap_units, fit.guard_units, fit.factor), (6, 10, 1.16))

    def test_costs_preserve_nonempty_donor_retrieval(self):
        record = dict(id="donor", domain="bbh", stages=[dict(inputs=[32], outputs=[16])])
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "bank.json"
            source.write_text(json.dumps({"records": [record], "neighbors": 8}))
            default = StageForecaster.load(source)
            calibrated = StageForecaster.load(source, costs=self.costs)
            view = dict(member=0, declared_input=32)
            meta = dict(chain_domain="bbh", stages=1, widths=(1,), observed={}, neighbor_cache={})
            self.assertEqual([row["id"] for row in default.neighbors(meta, 0, [view])],
                             [row["id"] for row in calibrated.neighbors(meta, 0, [view])])
            self.assertEqual(default.fit_sha256, calibrated.fit_sha256)
            self.assertEqual(default.records, calibrated.records)
            self.assertEqual(calibrated.fork().records, default.records)

    def test_invalid_profile_rejected(self):
        for key, (low, high) in COST_BOUNDS.items():
            for value in (low-1, high+1, True, float("nan"), None):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    StageForecaster(costs={**self.costs, key:value})
        for values in ({}, {**self.costs, "records": []}):
            with self.assertRaises(ValueError):
                StageForecaster(costs=values)
