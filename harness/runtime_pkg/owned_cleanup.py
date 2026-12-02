"""Signal only identity-verified process groups owned by this case."""
import json
import os
from pathlib import Path
import signal
import subprocess
from process_identity import identity, same, cuda_mask


def owned_members(row, root=Path('/proc')):
    root = Path(root)
    members = []
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) != row['pgrp'] or fields[0] == 'Z':
                continue
            current = identity(int(entry.name), root=root)
            if current['pgrp'] != row['pgrp'] or current['session'] != row['session']:
                raise RuntimeError('Owned group identity changed')
            if current['uid'] != row['uid']:
                raise RuntimeError('Owned group UID changed')
            if root == Path('/proc') and cuda_mask(current['pid']) != row['cuda_visible_devices']:
                raise RuntimeError('Owned group CUDA mask changed')
            members.append(current)
        except (FileNotFoundError, ProcessLookupError):
            pass
    return members


def live_registered_child(proc, row):
    if proc.poll() is not None:
        return False
    if same(row):
        return True
    if proc.poll() is not None:
        return False
    raise RuntimeError('Owned live process identity changed: ' + row['name'])


def stop_registered_child(proc, row, gpu, output):
    if gpu not in (0, 1) or proc.pid != row['pid']:
        raise ValueError('Unauthorized GPU or process ID')
    if row['pgrp'] != row['session'] or row['pgrp'] != row['pid'] or row['uid'] != os.getuid():
        raise RuntimeError('Refusing to signal an unowned process group')
    if not live_registered_child(proc, row):
        return proc.returncode
    for sig, seconds in ((signal.SIGINT if row['name'] == 'server' else signal.SIGTERM, 30),
                         (signal.SIGTERM, 15), (signal.SIGKILL, 10)):
        if not live_registered_child(proc, row):
            return proc.returncode
        members = owned_members(row)
        if not any(member['pid'] == row['pid'] for member in members):
            if not live_registered_child(proc, row):
                return proc.returncode
            raise RuntimeError('Owned root absent from selected process group')
        receipt = {'root': row, 'members': members, 'GPU': gpu,
                   'expected_mask': row['cuda_visible_devices'], 'signal': int(sig),
                   'foreign_selection': 'numeric process-group match only; foreign processes never signaled'}
        (Path(output) / ('CLEANUP_' + row['name'] + '_IDENTITIES.json')).write_text(
            json.dumps(receipt, indent=2) + '\n')
        if not live_registered_child(proc, row):
            return proc.returncode
        try:
            os.killpg(row['pgrp'], sig)
        except ProcessLookupError:
            if not live_registered_child(proc, row):
                return proc.returncode
            raise
        try:
            proc.wait(timeout=seconds)
            return proc.returncode
        except subprocess.TimeoutExpired:
            pass
    raise RuntimeError('Owned process did not exit')
