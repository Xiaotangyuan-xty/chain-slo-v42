from pathlib import Path
import csv, json, os, sys
import fcntl
from gate import passed, compare

with open("summary.lock", "a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    rows=[]
    comparisons={}
    for rate in [6,8]:
        reports={}
        for arm in ["ours_v0","ours_jit","jitserve"]:
            if not list(Path("formal").glob(f"ll8_{arm}_r{rate}_*/audit_pass.json")):
                continue
            path=passed("formal",arm,rate)
            d=json.loads((path.parent/"SINGLE.json").read_text())
            m=d["metrics"]
            g=m["all"]
            output=g["emitted_tokens"]
            prompt=g["weighted_tokens"]-8*output
            assert d['manifest']['window_seconds']==1800 and d['gate']=='PASS'
            rows.append(dict(rate=rate,arm=arm,credit_s=g['credit_per_second'],
                             leakage=g['leakage'],prompt_s=prompt/1800,output_s=output/1800,
                             raw_s=(prompt+output)/1800,weighted_s=g['weighted_tokens']/1800,
                             attainment=g['timely_rate'],latency=m['type:latency']['timely_rate'],
                             throughput=m['type:throughput']['timely_rate'],
                             workflow=m['type:workflow']['timely_rate'],roots=g['arrived'],
                             path=str(path.parent)))
            reports[arm]=path
        if len(reports)==3:
            for arm in ["ours_jit","jitserve"]:
                pair=compare(reports["ours_v0"],reports[arm])
                comparisons[f"{rate}_{arm}"]={k:pair[k] for k in ("gate","same_prompt_receipts","same_attempted_inputs")}
    if rows:
        with open("summary.tmp","w") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace("summary.tmp","summary.csv")
    Path("progress.tmp").write_text(json.dumps(dict(passed=len(rows),expected=6,comparisons=comparisons),indent=2))
    os.replace("progress.tmp","progress.json")
    print("FORMAL_PASS",len(rows),comparisons)
