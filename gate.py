from pathlib import Path
import sys,json
sys.path.insert(0, "harness")
from replay_http import compare

def passed(phase,arm,rate):
    results=list(Path(phase).glob(f"ll8_{arm}_r{rate}_*/audit_pass.json"))
    assert len(results)==1,(phase,arm,results)
    return results[0].parent / "http"

if __name__ == "__main__":
    ref=passed("smoke","ours_v0",6)
    for arm in ("ours_jit","jitserve"):
        pair=compare(ref,passed("smoke",arm,6))
        assert pair["gate"]=="PASS"
    passed("stress","ours_jit",8)
    print("SMOKE_PAIRS_AND_EXPIRY_PASS")
