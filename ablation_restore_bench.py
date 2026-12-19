import json
import time
from types import SimpleNamespace

from test_restore_waiting import reference_restore
from v0_scheduler import _restore_waiting

results = []
for size in (100, 1000, 4000, 8000):
    for ratio in (0.01, 0.1, 0.5):
        saved = [SimpleNamespace(request_id=f"r{i}") for i in range(size)]
        admitted = {group.request_id: group for group in saved[:max(1, int(size * ratio))]}
        current = list(admitted.values())[:max(1, len(admitted) // 2)]
        repeats = max(10, min(500, 100000 // size))
        started = time.perf_counter()
        for _ in range(repeats):
            reference_restore(saved, current, admitted)
        old = (time.perf_counter() - started) / repeats
        started = time.perf_counter()
        for _ in range(repeats):
            _restore_waiting(saved, current, admitted)
        new = (time.perf_counter() - started) / repeats
        results.append(dict(size=size, ratio=ratio, repeats=repeats,
                            old_ms=old * 1000, new_ms=new * 1000))
print(json.dumps(results, indent=2))
