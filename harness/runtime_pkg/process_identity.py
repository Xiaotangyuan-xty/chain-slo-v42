"""Stable Linux process identity and exact launch binding."""
import os
from pathlib import Path
import time


def identity(pid, timeout=3., root=Path('/proc')):
    root = Path(root)
    process = root / str(pid)
    until = time.monotonic() + timeout
    while True:
        before = (process / 'stat').read_text().rsplit(')', 1)[1].split()
        raw = (process / 'cmdline').read_bytes()
        after = (process / 'stat').read_text().rsplit(')', 1)[1].split()
        uid = process.stat().st_uid
        if before[19] != after[19] or before[2:4] != after[2:4]:
            raise RuntimeError('Process identity changed during snapshot')
        if raw and raw.endswith(b'\0'):
            argv = [value.decode() for value in raw.split(b'\0')[:-1]]
            if argv:
                return {'pid': pid, 'startticks': int(after[19]), 'ppid': int(after[1]),
                        'pgrp': int(after[2]), 'session': int(after[3]),
                        'argv': argv, 'uid': uid}
        if after[0] == 'Z':
            raise ProcessLookupError('Owned process is already a zombie')
        if time.monotonic() >= until:
            raise RuntimeError('Nonempty stable process argv unavailable')
        time.sleep(.005)


def matches(actual, registered):
    return bool(registered['argv']) and all(actual[key] == registered[key]
        for key in ('pid', 'startticks', 'pgrp', 'session', 'argv', 'uid'))


def cuda_mask(pid):
    values = [entry.split(b'=', 1)[1].decode()
              for entry in (Path('/proc') / str(pid) / 'environ').read_bytes().split(b'\0')
              if entry.startswith(b'CUDA_VISIBLE_DEVICES=')]
    if len(values) != 1:
        raise RuntimeError('Owned child GPU mask missing or ambiguous')
    return values[0]


def same(row):
    try:
        return matches(identity(row['pid']), row) and (
            'cuda_visible_devices' not in row or cuda_mask(row['pid']) == row['cuda_visible_devices'])
    except (FileNotFoundError, ProcessLookupError):
        return False


def bind_spawn(proc, expected_argv, mask, timeout=3.):
    row = identity(proc.pid, timeout=timeout)
    if row['argv'] != list(expected_argv):
        raise RuntimeError('Child argv differs from exact Popen command')
    if row['ppid'] != os.getpid() or row['uid'] != os.getuid():
        raise RuntimeError('Child parent or UID differs from launcher')
    if row['pgrp'] != row['session'] or row['pgrp'] != row['pid']:
        raise RuntimeError('Owned child is not a new session leader')
    if cuda_mask(proc.pid) != mask:
        raise RuntimeError('Child GPU mask differs from expected launch mask')
    if (Path('/proc') / str(proc.pid) / 'exe').resolve() != Path(expected_argv[0]).resolve():
        raise RuntimeError('Child executable differs from expected command')
    return {**row, 'expected_argv': list(expected_argv), 'stable_nonempty_argv': True,
            'exact_launch_argv_verified': True, 'actual_cuda_mask_verified': True}
