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


class HorizonClock(DecodeProgressClock):
    """Blend short-term decode speed with the cost of a sustained batch.

    Recent prompt bursts and completions skew the 48-step window. Track wall
    time and decoder progress separately so stalled steps count toward cost.
    """

    def __init__(self):
        super().__init__()
        self.wall = 0.0
        self.ticks = 0.0

    def observe(self, seconds, ready, advanced):
        super().observe(seconds, ready, advanced)
        if not ready or seconds < 0.002:
            return
        wall, ticks = self._samples[-1]
        decay = 1.0 - 1.0 / 192
        self.wall = decay * self.wall + wall
        self.ticks = decay * self.ticks + ticks

    def estimate(self):
        recent = super().estimate()
        if self.ticks < 48 or recent >= 0.75:
            return recent
        sustained = self.wall / self.ticks
        # Limit lag after a change in the operating point.
        clipped = max(0.8 * recent, min(sustained, 1.2 * recent))
        return min(0.75, max(0.01, (recent + 2 * clipped) / 3))
