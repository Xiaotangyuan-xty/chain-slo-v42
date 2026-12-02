"""Serialized startup with progress-aware, bounded loading waits."""
import fcntl
import json
from pathlib import Path
import time


class StartupBudget:
    def __init__(self, now, idle_seconds=900., max_seconds=7200.):
        self.start = self.progress = now
        self.idle = idle_seconds
        self.maximum = max_seconds
        self.signature = None

    def observe(self, now, signature):
        if signature != self.signature:
            self.signature = signature
            self.progress = now
        return self.expired(now)

    def expired(self, now):
        return now - self.start >= self.maximum or now - self.progress >= self.idle

    def describe(self, now):
        return {'startup_elapsed_seconds': now - self.start,
                'seconds_without_observed_progress': now - self.progress,
                'idle_bound_seconds': self.idle, 'absolute_bound_seconds': self.maximum}


def process_progress(pid, output):
    process = Path('/proc') / str(pid)
    stat = (process / 'stat').read_text().rsplit(')', 1)[1].split()
    io = {}
    for line in (process / 'io').read_text().splitlines():
        key, value = line.split(':')
        io[key] = int(value)
    logs = [(Path(output) / (name + '.log')).stat().st_size
            if (Path(output) / (name + '.log')).exists() else 0
            for name in ('server.stdout', 'server.stderr', 'predictor.stdout', 'predictor.stderr')]
    return (int(stat[11]), int(stat[12]), io.get('read_bytes', 0), io.get('rchar', 0), *logs)


class SerializedStartup:
    def __init__(self, study, status):
        self.study = Path(study)
        self.status = status
        self.file = None

    def __enter__(self):
        self.file = (self.study / 'OWN_STARTUP.lock').open('a+')
        while True:
            try:
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                self.status('WAITING_OWN_STARTUP_SLOT', foreign_processes_untouched=True)
                if (self.study / 'HOLD.json').exists():
                    raise RuntimeError('HOLD during startup wait')
                time.sleep(2)

    def __exit__(self, *args):
        fcntl.flock(self.file, fcntl.LOCK_UN)
        self.file.close()


def monitor_loading(proc, budget, output, status, label):
    now = time.monotonic()
    signature = process_progress(proc.pid, output)
    if budget.observe(now, signature):
        raise TimeoutError(label + ' made no progress or exceeded its startup bound')
    if now - getattr(budget, 'last_report', -1e100) >= 5:
        budget.last_report = now
        pressure = {name: Path('/proc/pressure', name).read_text()
                    for name in ('io', 'memory', 'cpu')}
        row = {'monotonic': now, 'pid': proc.pid, 'label': label,
               'progress_signature': signature, **budget.describe(now), 'host_pressure': pressure}
        with (Path(output) / 'STARTUP_RESOURCE_SAMPLES.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        status(label, **budget.describe(now))
