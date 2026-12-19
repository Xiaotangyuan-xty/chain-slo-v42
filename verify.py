import json,sys,hashlib
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'harness'))
from replay_http import audited_trace
out=Path(sys.argv[1])
model,arm,rate,phase=sys.argv[2:]
result,attempted,finished=audited_trace(out/'http')
single=json.loads((out/'SINGLE.json').read_text())
manifest=result['manifest']
cfg=single['runtime']
assert single['gate']=='PASS' and single['swap_aborts']==0 and result['metrics']==single['metrics']
assert manifest['accounting_version']==2 and manifest['smoke']==(phase=='smoke')
assert manifest['window_seconds']==(dict(smoke=180,stress=60,formal=1800)[phase])
assert cfg.get('tensor_parallel_size',1)==(1 if model=='ll8' else 2)
study=Path('/mnt/nvme1/xty/studies/mixed_llm_v1_20261216')
wl=study/f'cases_wf20fixed/mix771_r{rate}p0/WORKLOAD.json'
assert hashlib.sha256(wl.read_bytes()).hexdigest()==manifest['workload_sha256']
if arm=='ours_jit':
 assert cfg['scheduler']=='ours_jitserve.ArtifactChainScheduler' and cfg['native_stop'] and cfg['backend']=='jitserve'
 assert not cfg['use_prediction'] and not cfg['use_graph_matching'] and cfg['kv_knee_cap_ratio']==1
if arm in ('ours_v0','ours_jit'):
 assert cfg['kv_knee_cap_ratio']==1 and cfg['v3']['mode']=='a' and cfg.get('ablation','full')=='full'
 assert cfg['kv_bw_work_enabled'] and cfg['kv_knee_cap_enabled'] and cfg['domain_agnostic'] and cfg['urgency_lambda']==0
 assert cfg['stage0_kv_cap_blocks']==int(cfg['kv_parity_tokens']/cfg['block_size'])
 assert cfg['fit_sha256']==hashlib.sha256((study/'assets/OURS1_FIT_MODEL_MIXED_V1.json').read_bytes()).hexdigest()
if arm=='jitserve':
 assert single['arm']=='jitserve-native' and cfg['official_training_graphs']>0
 assert cfg['scheduler']=='jitserve.scheduler.slo_scheduler.SLOScheduler'
assert cfg['max_model_len']==(8192 if model=='ll8' else 12288)
rows=[r for r in json.loads((out/'http/ROOTS.json').read_text()) if r['phase']=='main']
assert {r['request_type'] for r in rows}=={0,1,2}
for r in rows:
 if r['request_type']==2:
  assert r['received_slo']==[2,.1,20] and abs(r['deadline']-r['planned']-20*len(r['topology']))<1e-5
ends=Counter(x['finish_reason'] for r in rows for stage in r['stages'] for x in stage if x['end'] is not None)
if arm in ('jitserve','ours_jit'):
 assert set(ends)=={'stop'},ends
if phase=='smoke':assert len(finished)==len(attempted) and len(rows)==12
assert single['kv_capacity_tokens']==451424
assert cfg['slots']==128 and cfg['max_num_batched_tokens']==512
if phase=='stress':
 assert 'expired_running' in result['metrics']['all']['outcomes'],result['metrics']['all']
summary=dict(model=model,arm=arm,rate=int(rate),phase=phase,receipts=dict(ends),results=result['metrics']['all'],kv=single['kv_capacity_tokens'],path=str(out))
(out/'audit_pass.json').write_text(json.dumps(summary,indent=2))
print("AUDIT_PASS",model,arm,rate,ends,summary['results']['credit_per_second'])
