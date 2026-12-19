"""Re-audit a completed Ours/FCFS pair without repeating its GPU window."""
import argparse
import csv
import json
from pathlib import Path

from formal_pair import audit_artifact, dump, metrics
from harness.replay_http import audited_trace, compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pair", type=Path)
    args = parser.parse_args()
    root = args.pair.resolve()
    config = json.loads((root / "PAIR_CONFIG.json").read_text())
    assert config["arms"] == ["baseline", "fcfs"]
    assert config["window"] == 1800
    rows = []
    for order, arm in enumerate(config["arms"]):
        directory = root / arm
        single = json.loads((directory / "SINGLE.json").read_text())
        result, _, _ = audited_trace(directory / "http")
        assert result["metrics"] == single["metrics"] and single["gate"] == "PASS"
        assert not single["swap_aborts"]
        assert single["manifest"]["window_seconds"] == 1800
        runtime = single["runtime"]
        assert runtime["max_model_len"] == config["context"]
        assert runtime["max_num_batched_tokens"] == 512 and runtime["slots"] == 128
        assert not single.get("policy_outcomes", {}).get("engine_abort")
        if arm == "baseline":
            assert single["arm"] == "ours"
            assert runtime["backend"] == "jitserve" and runtime["native_stop"]
            assert runtime["scheduler"] == "ours_jitserve.ArtifactChainScheduler"
            assert runtime["costs"] is None and runtime["policy_flags"] == ""
            assert not runtime["idle_rescue"] and runtime["latency_tbt_gate"]
        else:
            assert single["arm"] == "sarathi-style-jitserve-artifact"
            assert runtime["scheduler"] == "vllm.core.scheduler.Scheduler"
            assert runtime["policy"] == "fcfs" and not runtime["prediction"]
        assert (root / f"{arm}.err").stat().st_size == 0
        rows.append(dict(model=config["model"], rate=config["rate"], arm=arm,
                         order=order, path=str(directory), **metrics(single)))
    assert rows[0]["gpu_uuids"] == rows[1]["gpu_uuids"]
    pair = compare(root / "baseline/http", root / "fcfs/http")
    audit_artifact()
    dump(root / "PAIR_RESULT.json", dict(config, rows=rows))
    with (root / "PAIR_RESULT.csv").open("w", newline="") as stream:
        fields = [key for key in rows[0] if key not in ("outcomes", "gpu_uuids")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fields} for row in rows])
    dump(root / "audit_pass.json", dict(pair=pair, offline_reaudit=True, **config))
    print("FORMAL_PAIR_PASS", root)


if __name__ == "__main__":
    main()
