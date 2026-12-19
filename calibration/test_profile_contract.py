import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from formal_pair import MODELS


class ProfileContractTests(unittest.TestCase):
    def test_all_five_profiles_match_formal_launch_configuration(self):
        self.assertEqual(len(MODELS), 5)
        for model, (tp, context) in MODELS.items():
            with self.subTest(model=model):
                profile = json.loads((ROOT / "calibration/profiles" / f"{model}.json").read_text())
                identity = profile["identity"]
                self.assertEqual(identity["model"], model)
                self.assertEqual(identity["tp"], tp)
                self.assertEqual(identity["context"], context)
                self.assertEqual(identity["slots"], 128)
                self.assertEqual(identity["batch"], 512)
                self.assertEqual(set(profile["parameters"]),
                                 {"prefill_tokens_per_decode_unit", "interstage_gap_decode_units",
                                  "forecast_guard_decode_units", "service_safety_factor"})


if __name__ == "__main__":
    unittest.main()
