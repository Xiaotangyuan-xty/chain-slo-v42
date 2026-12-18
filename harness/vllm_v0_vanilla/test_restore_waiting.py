from collections import deque
import random
from types import SimpleNamespace
import unittest

from v0_scheduler import _restore_waiting


def reference_restore(saved, current, admitted):
    saved = deque(saved)
    remaining = {sg.request_id for sg in current}
    for request_id, group in admitted.items():
        if request_id not in remaining:
            saved.remove(group)
    for group in reversed(current):
        if group.request_id not in admitted:
            saved.appendleft(group)
    return saved


class RestoreWaitingTests(unittest.TestCase):
    def test_randomized_equivalence(self):
        for seed in range(1000):
            rng = random.Random(seed)
            saved = [SimpleNamespace(request_id=f"r{i}") for i in range(rng.randrange(80))]
            rng.shuffle(saved)
            admitted = {group.request_id: group for group in saved if rng.random() < 0.6}
            current = [group for group in saved
                       if group.request_id in admitted and rng.random() < 0.5]
            extra = [SimpleNamespace(request_id=f"new{i}") for i in range(rng.randrange(5))]
            current = extra + current
            rng.shuffle(current)
            expected = reference_restore(saved, current, admitted)
            actual = _restore_waiting(saved, current, admitted)
            self.assertEqual(
                [group.request_id for group in actual],
                [group.request_id for group in expected],
                (seed, [g.request_id for g in saved], list(admitted),
                 [g.request_id for g in current]),
            )


if __name__ == "__main__":
    unittest.main()
