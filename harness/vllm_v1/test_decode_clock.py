import unittest

from ours1.decode_clock import DecodeProgressClock


class DecodeProgressClockTests(unittest.TestCase):
    def test_mixed_steps_change_the_prediction_above_old_ceiling(self):
        clock = DecodeProgressClock()
        for _ in range(4):
            clock.observe(0.08, 4, 4)
        self.assertEqual(clock.estimate(), 0.05)
        for _ in range(4):
            clock.observe(0.40, 4, 4)
        self.assertAlmostEqual(clock.estimate(), 0.24)

    def test_partial_progress_and_stalls_charge_wall_time(self):
        clock = DecodeProgressClock()
        for _ in range(4):
            clock.observe(0.1, 4, 2)
            clock.observe(0.1, 4, 0)
        self.assertAlmostEqual(clock.estimate(), 0.40)

    def test_no_ready_decoder_and_short_noop_are_excluded(self):
        clock = DecodeProgressClock()
        for _ in range(12):
            clock.observe(0.5, 0, 0)
            clock.observe(0.001, 4, 4)
        self.assertEqual(clock.estimate(), 0.05)

    def test_history_expires_and_long_outliers_are_bounded(self):
        clock = DecodeProgressClock()
        for _ in range(8):
            clock.observe(3.0, 4, 0)
        self.assertEqual(clock.estimate(), 0.75)
        for _ in range(48):
            clock.observe(0.075, 4, 4)
        self.assertAlmostEqual(clock.estimate(), 0.075)
