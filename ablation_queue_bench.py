import json
import random
import time
from types import SimpleNamespace

import vllm
from jitserve.scheduler.policy import FCFSPolicy

policy = FCFSPolicy()
results = []
for size in (32, 128, 1000, 4000, 8000):
    repeats = max(20, min(1000, 200000 // size))
    for mode in ("shuffled", "nearly_sorted"):
        groups = [SimpleNamespace(arrival_time=float(i)) for i in range(size)]
        random.Random(1234).shuffle(groups)
        if mode == "nearly_sorted":
            groups.sort(key=policy.get_priority)
            tail = max(1, size // 20)
            tail_items = groups[-tail:]
            random.Random(5678).shuffle(tail_items)
            groups[-tail:] = tail_items
        started = time.perf_counter()
        for _ in range(repeats):
            sorted(groups, key=policy.get_priority)
        once = (time.perf_counter() - started) / repeats
        started = time.perf_counter()
        for _ in range(repeats):
            once_sorted = sorted(groups, key=policy.get_priority)
            sorted(once_sorted, key=policy.get_priority)
        twice = (time.perf_counter() - started) / repeats
        results.append(dict(size=size, mode=mode, repeats=repeats,
                            once_ms=once * 1000, twice_ms=twice * 1000))
print(json.dumps(results, indent=2))
