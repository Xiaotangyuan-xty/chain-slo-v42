import unittest

import numpy as np

from fit_costs import BASE, fit, metrics


class ProbeTests(unittest.TestCase):
    def test_recover_costs_from_exact_critical_paths(self):
        rng = np.random.default_rng(34)
        tokens = rng.integers(64, 4096, 500)
        decode = rng.integers(16, 512, 500)
        gaps = rng.integers(0, 4, 500)
        actual = 1.12 * (decode + tokens / 320 + gaps * 10) + 8
        rows = (tokens, decode, gaps, actual, np.full(500, .04))
        first = (tokens, 1 + tokens / 320)
        params = fit(rows, first)
        np.testing.assert_allclose(params, (320, 10, 8, 1.12))
        self.assertLess(metrics(rows, first, params)["mae_s"], 1e-8)
        self.assertGreater(metrics(rows, first, BASE)["mae_s"], 0.1)

    def test_cost_loss_penalizes_underprediction(self):
        fixed = np.ones(20)
        rows = (fixed*256, fixed*32, fixed, fixed*64, fixed*.1)
        first = (fixed*256, fixed*2)
        low = metrics(rows, first, (256, 20, 10, 1))
        high = metrics(rows, first, (256, 20, 12, 1))
        self.assertEqual(low["coverage"], 0)
        self.assertEqual(high["coverage"], 1)
        self.assertAlmostEqual(low["loss"], 3 * high["loss"])
