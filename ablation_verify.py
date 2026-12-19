import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "harness"))
from replay_http import audited_trace

out = Path(sys.argv[1])
model, arm, rate, phase, variant = sys.argv[2:]
rate = int(rate)
result, attempted, finished = audited_trace(out / "http")
single = json.loads((out / "SINGLE.json").read_text())
manifest = result["manifest"]
cfg = single["runtime"]
assert single["gate"] == "PASS" and single["swap_aborts"] == 0
assert result["metrics"] == single["metrics"]
assert manifest["accounting_version"] == 2 and manifest["smoke"] == (phase == "smoke")
assert manifest["window_seconds"] == dict(smoke=180, stress=60, formal=1800)[phase]
assert cfg.get("tensor_parallel_size", 1) == (1 if model == "ll8" else 2)
study = Path("/mnt/nvme1/xty/studies/mixed_llm_v1_20261216")
workload = study / f"cases_wf20fixed/mix771_r{rate}p0/WORKLOAD.json"
assert hashlib.sha256(workload.read_bytes()).hexdigest() == manifest["workload_sha256"]
assert cfg["max_model_len"] == (8192 if model == "ll8" else 12288)
assert single["kv_capacity_tokens"] == (451424 if model == "ll8" else {"q14": 602512, "q32": 314400}[model])
assert cfg["slots"] == 128 and cfg["max_num_batched_tokens"] == 512

if arm == "ours_jit":
    expected = dict(kv="full", planner="full", expiry="both", visibility="planner", v3="a")
    changes = {
        "full": {},
        "queue_all": {"visibility": "all"},
        "fast_track": {},
        "waiting_only": {"expiry": "waiting_only"},
        "running_only": {"expiry": "running_only"},
        "expiry_off": {"expiry": "off"},
        "myopic": {"planner": "myopic_stage"},
        "no_future_credit": {"planner": "no_future_credit"},
        "no_future_work": {"planner": "no_future_work"},
        "no_future_critical": {"planner": "no_future_critical"},
        "no_successor_boost": {"planner": "no_successor_boost"},
        "no_cohort_packing": {"planner": "no_cohort_packing"},
        "no_standby_refill": {"planner": "no_standby_refill"},
        "v3_off": {"v3": "off"},
        "kv_bw_off": {"kv": "plus_ac"},
        "kv_cap_off": {"kv": "plus_ab"},
        "kv_both_off": {"kv": "plus_a"},
    }
    assert cfg["policy_flags"] == ("" if variant == "full" else variant)
    if variant in ("A", "B", "C", "AB", "AC", "BC", "ABC", "D", "BD", "CD", "BCD", "E", "BE", "DE", "BDE"):
        changes[variant] = {}
    assert variant in changes, variant
    expected.update(changes[variant])
    myopic = expected["planner"] == "myopic_stage"
    assert cfg["scheduler"] == "ours_jitserve.ArtifactChainScheduler"
    assert cfg["native_stop"] and cfg["backend"] == "jitserve"
    assert not cfg["use_prediction"] and not cfg["use_graph_matching"] and not cfg["use_online_refinement"]
    assert cfg["ablation"] == expected["kv"] and cfg["v3"]["mode"] == expected["v3"]
    assert cfg["planner_ablation"] == expected["planner"]
    assert cfg["expiry_mode"] == expected["expiry"] and cfg["native_visibility"] == expected["visibility"]
    assert cfg["fast_track"] == (variant == "fast_track")
    assert cfg["domain_agnostic"] and cfg["urgency_lambda"] == 0
    assert cfg["include_future_work"] == (expected["planner"] != "no_future_work" and not myopic)
    assert cfg["include_future_critical"] == (expected["planner"] != "no_future_critical" and not myopic)
    assert cfg["include_future_credit"] == (expected["planner"] != "no_future_credit" and not myopic)
    assert cfg["fit_sha256"] == hashlib.sha256((study / "assets/OURS1_FIT_MODEL_MIXED_V1.json").read_bytes()).hexdigest()
    assert cfg["kv_knee_cap_ratio"] == 1
    expected_cap = int(cfg["kv_parity_tokens"] / cfg["block_size"]) if cfg["kv_knee_cap_enabled"] else None
    assert cfg["stage0_kv_cap_blocks"] == expected_cap
    assert cfg["kv_bw_work_enabled"] == (expected["kv"] in ("full", "plus_ab"))
    assert cfg["kv_knee_cap_enabled"] == (expected["kv"] in ("full", "plus_ac"))
elif arm == "fcfs":
    assert single["arm"] == "sarathi-style-jitserve-artifact"
    assert cfg["scheduler"] == "vllm.core.scheduler.Scheduler" and cfg["policy"] == "fcfs"
    assert cfg["chunked_prefill"] and not cfg["prediction"]
elif arm == "jitserve":
    assert single["arm"] == "jitserve-native" and cfg["official_training_graphs"] > 0
    assert cfg["scheduler"] == "jitserve.scheduler.slo_scheduler.SLOScheduler"
else:
    raise AssertionError(arm)

rows = [r for r in json.loads((out / "http/ROOTS.json").read_text()) if r["phase"] == "main"]
assert {r["request_type"] for r in rows} == {0, 1, 2}
for row in rows:
    if row["request_type"] == 2:
        assert row["received_slo"] == [2, .1, 20]
        assert abs(row["deadline"] - row["planned"] - 20 * len(row["topology"])) < 1e-5
ends = Counter(x["finish_reason"] for row in rows for stage in row["stages"] for x in stage if x["end"] is not None)
assert set(ends) == {"stop"}, ends
if phase == "smoke":
    assert len(rows) == 12 and finished
if phase == "stress" and arm == "ours_jit":
    outcomes = result["metrics"]["all"]["outcomes"]
    if expected["expiry"] in ("both", "running_only"):
        assert "expired_running" in outcomes, outcomes
    else:
        assert "expired_running" not in outcomes, outcomes
    if expected["expiry"] == "off":
        assert "expired_waiting" not in outcomes, outcomes

summary = dict(model=model, arm=arm, variant=variant, rate=rate, phase=phase,
               receipts=dict(ends), results=result["metrics"]["all"],
               kv=single["kv_capacity_tokens"], path=str(out))
(out / "audit_pass.json").write_text(json.dumps(summary, indent=2))
print("AUDIT_PASS", model, variant, rate, ends, summary["results"]["credit_per_second"])
