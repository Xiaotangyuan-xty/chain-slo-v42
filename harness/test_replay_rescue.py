import json
import unittest

from replay_http import AnewStream, summarize


class RescueReplayTests(unittest.TestCase):
    def receipt(self, count, reason="stop", stop_reason=None, computed=None):
        receipt = dict(prompt_tokens=2, prompt_sha256="hash", output_tokens=count, reason=reason)
        if stop_reason is not None:
            receipt.update(policy_outcome=stop_reason, computed_prompt_tokens=computed)
        return (json.dumps(dict(replay_receipt=receipt)) + "\0").encode()

    def row(self, target=4):
        return dict(target=target, output_tokens=0, first_token=None,
                    prompt_tokens=None, finish_reason=None)

    def root(self, row, status):
        return dict(collection_id=0, phase="main", domain="lmsys_single", request_type=1,
                    slo_tier=1, received_slo=[.8, .08, .02], topology=[1],
                    planned=0, start=0, deadline=.02, end=10, status=status,
                    stages=[[dict(member=0, **row)]])

    def metrics(self, root):
        manifest = dict(accounting_version=2, window_seconds=1800, smoke=False,
                        roots=[0], workload_sha256="work", freeze_sha256="freeze", seed=1)
        return summarize(manifest, [root], 1800)["metrics"]["all"]

    def test_late_rescue_completion_is_miss_with_raw_work(self):
        row = self.row()
        stream = AnewStream(row)
        stream.feed(self.receipt(4), 10)
        self.assertTrue(stream.finalize())
        result = self.metrics(self.root(row, "COMPLETE"))
        self.assertEqual(result["credit"], 0)
        self.assertEqual(result["outcomes"]["slo_miss"]["roots"], 1)
        self.assertEqual(result["weighted_tokens"], 34)
        self.assertEqual(result["emitted_tokens"], 4)
        self.assertEqual(result["weighted_tokens"] - 7 * result["emitted_tokens"], 6)

    def test_preemption_and_unstarted_ttl_receipts(self):
        for reason, count, computed, weighted in (("rescue_preempted", 2, 2, 18),
                                                 ("rescue_expired", 0, 0, 0)):
            with self.subTest(reason=reason):
                row = self.row()
                stream = AnewStream(row)
                stream.feed(self.receipt(count, "abort", reason, computed), 10)
                self.assertFalse(stream.finalize())
                result = self.metrics(self.root(row, "TERMINATED"))
                self.assertEqual(result["outcomes"][reason]["weighted_tokens"], weighted)
                self.assertEqual(result["credit"], 0)


if __name__ == "__main__":
    unittest.main()
