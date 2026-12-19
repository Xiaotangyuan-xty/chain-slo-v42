import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fit_costs import samples


class SampleSelectionTests(unittest.TestCase):
    def test_service_and_ttft_share_root_eligibility(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "http").mkdir()
            runtime = dict(backend="jitserve", policy_flags="", v3=dict(mode="a"),
                           kv_knee_cap_ratio=1, tensor_parallel_size=1, max_model_len=8192,
                           fit_sha256="fit", slots=128, max_num_batched_tokens=512)
            (root / "SINGLE.json").write_text(json.dumps(dict(gate="PASS", swap_aborts=0, runtime=runtime)))
            (root / "SERVER_CONFIG.json").write_text(json.dumps(dict(argv=["--model", "test-model"])))
            (root / "http/START.json").write_text(json.dumps(dict(origin=0, cutoff=240, seed=38101)))
            roots, logs = [], []
            for index in range(120):
                roots.append(dict(chain_id=f"single-{index}", phase="main", status="COMPLETE",
                                  end=50, stages=[[dict(member=0, prompt_tokens=64, output_tokens=16,
                                                       start=0, first_token=11.1, end=50)]]))
                logs.append(f"FIT_DISPATCH single-{index} 0 0 11 .05")
            for index in range(12):
                stages = [[dict(member=0, prompt_tokens=64, output_tokens=16,
                                start=0, first_token=11.1, end=20)],
                          [dict(member=0, prompt_tokens=64, output_tokens=16,
                                start=21, first_token=22.1, end=50)]]
                roots.append(dict(chain_id=f"workflow-{index}", phase="main", status="COMPLETE",
                                  end=50, stages=stages))
                logs.extend((f"FIT_DISPATCH workflow-{index} 0 0 11 .05",
                             f"FIT_DISPATCH workflow-{index} 1 0 22 .05"))
            for chain, phase, status in (("late", "main", "COMPLETE"),
                                         ("incomplete", "main", "TERMINATED"),
                                         ("warmup", "warmup", "COMPLETE")):
                roots.append(dict(chain_id=chain, phase=phase, status=status, end=200,
                                  stages=[[dict(member=0, prompt_tokens=64, output_tokens=16,
                                                start=0, first_token=190.1, end=200)]]))
                logs.append(f"FIT_DISPATCH {chain} 0 0 190 .05")
            (root / "http/ROOTS.json").write_text(json.dumps(roots))
            (root / "server.log").write_text("\n".join(logs))
            identity, seed, rows, first, selection = samples(root, with_details=True)
            self.assertEqual(rows.shape[1], 132)
            self.assertEqual(first.shape[1], 144)
            self.assertEqual(selection["eligible"], 132)
            self.assertEqual(selection["late_dispatch"], 1)
            self.assertEqual(selection["incomplete"], 1)
            self.assertEqual(selection["non_main"], 1)
            self.assertEqual(selection["roots"], 135)
            self.assertEqual(selection["load_segment_0"], 132)
            self.assertEqual(selection["ttft_members"], 144)
            self.assertEqual(seed, 38101)
            self.assertEqual(identity["model"], "test-model")


if __name__ == "__main__":
    unittest.main()
