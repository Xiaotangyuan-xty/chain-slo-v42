"""A load-sensitive wall time per token of an already decoding request."""

from collections import deque


class DecodeProgressClock:
    def __init__(self):
        self._samples = deque(maxlen=48)

    def observe(self, seconds, ready, advanced):
        # A ready decoder only earns a tick if it emitted a new token. Time
        # spent on mixed steps, or on a model step that stalls ready decoders,
        # still counts. Idle steps and prompt-only warmup do not.
        if ready and seconds >= 0.002:
            self._samples.append((min(seconds, 0.75), advanced / ready))

    def estimate(self):
        if len(self._samples) < 8:
            return 0.05
        wall = sum(seconds for seconds, _ in self._samples)
        ticks = sum(ticks for _, ticks in self._samples)
        return max(0.01, min(0.75, wall / ticks)) if ticks else 0.75
