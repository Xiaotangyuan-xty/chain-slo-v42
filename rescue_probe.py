"""Build an immutable 1800-second functional workload for Idle-Only Rescue."""
import hashlib
import json
from pathlib import Path


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory):
    if directory.exists():
        raise ValueError(f"refusing to replace an existing study: {directory}")
    tasks, roots = [], []
    specifications = [
        (0.0, 128, 256, 1800.0),
        (0.05, 256, 512, 1.0),
        (3.0, 1024, 1056, 1800.0),
        (4.0, 16, 32, 1.0),
        (30.0, 4096, 5120, 1800.0),
        (31.0, 64, 128, 1.0),
    ]
    for index, (arrival, target, cap, deadline) in enumerate(specifications):
        task = f"rescue-probe-38107-{index}"
        prompt = task + ":" + " data" * 64
        entry = dict(prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                     output_tokens=target, generation_cap=cap)
        tasks.append(dict(id=task, domain="lmsys_single", frozen_replay=True,
                          replay_stages=[[entry]]))
        roots.append(dict(task_id=task, collection_id=index, arrival_offset_seconds=arrival,
                          domain="lmsys_single", request_type=1, stage_widths=[1],
                          received_slo=[.8, .08, deadline]))
    name = "data/replay/data/prepared/rescue_formal.json"
    digest = save(directory / name, tasks)
    save(directory / "REPLAY_FREEZE.json", dict(gate="PASS", files={name: digest}))
    save(directory / "WORKLOAD.json", dict(H=1800, seed=38107, main=roots, N=len(roots),
                                           rate=len(roots) / 1800))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    build(args.directory.resolve())
