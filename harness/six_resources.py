"""Cooperative, per-node isolation for six-method Slurm allocations."""
from contextlib import contextmanager, ExitStack, nullcontext
import fcntl
import os
from pathlib import Path
import socket
import time


def lock_directory():
    path = Path("/tmp") / f"six-replay-{os.getuid()}-{socket.gethostname()}"
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise RuntimeError("untrusted replay lock directory")
    return path


def core_groups(allowed):
    # Use Linux package + core IDs, not Slurm's abstract CPU numbering.
    groups = {}
    for cpu in sorted(allowed):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = int((topology / "physical_package_id").read_text())
        core = int((topology / "core_id").read_text())
        groups.setdefault((package, core), cpu)
    return groups


@contextmanager
def lease_cores(directory, groups, count):
    if len(groups) < count:
        raise RuntimeError(f"need {count} physical cores, affinity allows {len(groups)}")
    while True:
        # All or nothing: never block on a core while holding partial leases.
        with ExitStack() as locks:
            selected = []
            for (package, core), cpu in groups.items():
                handle = locks.enter_context((directory / f"core-{package}-{core}").open("a"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                selected.append(cpu)
                if len(selected) == count:
                    yield selected
                    return
        time.sleep(5)


@contextmanager
def pinned_cpus(tp):
    allowed = os.sched_getaffinity(0)
    directory = lock_directory()
    groups = core_groups(allowed)
    with lease_cores(directory, groups, 8 * tp) as selected:
        try:
            os.sched_setaffinity(0, selected)
            if os.sched_getaffinity(0) != set(selected):
                raise RuntimeError("CPU affinity did not bind")
            yield dict(node=socket.gethostname(), allowed_cpus=sorted(allowed),
                       pinned_cpus=selected, physical_cores=[
                           list(key) for key, cpu in groups.items() if cpu in selected])
        finally:
            os.sched_setaffinity(0, allowed)


def predictor_lock(arm):
    # Both online JITServe and one-shot LTR launch a QRF sidecar.
    if arm not in ("jitserve", "ltr"):
        return nullcontext()
    return exclusive_predictor(lock_directory())


@contextmanager
def exclusive_predictor(directory):
    with (directory / "qrf").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield

