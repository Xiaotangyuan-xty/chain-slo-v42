"""Synthetic service probes, disjoint seeds and prompts, independent of formal traces."""
import hashlib
import json
import random
from pathlib import Path


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory, seed, *, mixed=False):
    rng = random.Random(seed)
    tasks, jobs = [], []
    arrival = 0.
    types = [0] * 7 + [1] * 7 + [2]
    for i in range(1440):
        # Three load phases of 80 seconds each. Include parallel joins.
        t = i / 3 if i < 240 else (80 + (i - 240) / 9 if i < 960 else 160 + (i - 960) / 6)
        kind = 2 if i % 6 == 0 else 1
        tier = i % 4 + 1
        slo = [2, .1, 120]
        if mixed:
            if i % len(types) == 0:
                rng.shuffle(types)
            kind = types[i % len(types)]
            arrival += rng.expovariate(7)
            if arrival >= 180:
                break
            t = arrival
            slo = [2, .1, 20] if kind == 2 else [.8*tier, .08*tier, 8*tier]
        widths = rng.choice([[1, 1], [1, 1, 1, 1], [1, 2, 1]]) if kind == 2 else [1]
        domain = "deepresearch" if len(widths) > 1 else "lmsys_single"
        task = f"probe-{seed}-{i}"
        stages = []
        for stage, width in enumerate(widths):
            members = []
            for index in range(width):
                size = rng.choice([64, 128, 256, 512, 1024, 2048, 3072])
                if mixed and kind != 2:
                    size = rng.choice([48, 96, 160, 256, 512, 1024])
                prompt = f"{task}-{stage}-{index}:" + " data" * size
                output = rng.choice([16, 32, 64, 96, 128, 192, 256, 384])
                if mixed and kind != 2:
                    output = rng.choice([48, 96, 128, 192, 256, 320, 448, 700])
                members.append(dict(prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                    output_tokens=output, generation_cap=1024 if mixed else 512))
            stages.append(members)
        tasks.append(dict(id=task, domain=domain, frozen_replay=True, replay_stages=stages))
        jobs.append(dict(task_id=task, collection_id=i, arrival_offset_seconds=t, domain=domain,
                         request_type=kind, stage_widths=widths,
                         received_slo=slo))
    name = "data/replay/data/prepared/probes_formal.json"
    digest = save(directory / name, tasks)
    save(directory / "REPLAY_FREEZE.json", dict(gate="PASS", files={name:digest}))
    save(directory / "WORKLOAD.json", dict(H=180 if mixed else 240, seed=seed, main=jobs, N=len(jobs), rate=7 if mixed else 6))


if __name__ == "__main__":
    build(Path("train"), 38101)
    build(Path("holdout"), 38102)
    build(Path("mixed"), 38103, mixed=True)
