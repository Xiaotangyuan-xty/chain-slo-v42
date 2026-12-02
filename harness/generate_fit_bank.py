"""Generate diverse multi-topology FIT records using Meta-Llama-3.1-8B-Instruct on A40."""
import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import time

UUIDS = {
    0: 'GPU-ff8c7d5c-f75c-26e1-43de-b40ca283f938',
    1: 'GPU-f5874940-7f3b-ad3e-b810-bc7dda423d1a',
}
STOP_TOKEN_IDS = [128001, 128008, 128009]
DEFAULT_MODEL_META = {
    'schema': 'stage98-public-multi-topology-fit-eos/v2',
    'neighbors': 32,
    'service_safety_factor': 1.08,
    'prefill_tokens_per_decode_unit': 256.0,
    'interstage_gap_decode_units': 24.0,
    'forecast_guard_decode_units': 25.0,
    'kv_horizon_tokens': 50,
    'residence_tokens': 50,
    'incumbent_density_factor': 1.25,
    'online_window_capacity': 128,
    'online_donors_required_per_topology': 3,
    'active_cold_probes': 4,
    'model_key': 'llama8',
    'domains': ['deepresearch', 'mathematics', 'bbh', 'pubmedqa'],
}


def sha256_file(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_gpu_idle(gpu):
    expected_uuid = UUIDS[gpu]
    info = subprocess.check_output(
        ['nvidia-smi', '-i', str(gpu), '--query-gpu=index,uuid,memory.used,utilization.gpu',
         '--format=csv,noheader,nounits'],
        text=True, timeout=10,
    ).strip()
    idx, uuid, mem, util = [x.strip() for x in next(csv.reader(io.StringIO(info)))]
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
        text=True, timeout=10,
    ).strip()
    active = [r for r in csv.reader(io.StringIO(apps)) if len(r) >= 3 and r[0].strip() == expected_uuid]
    if int(idx) != gpu or uuid != expected_uuid or int(mem) != 0 or int(util) != 0 or active:
        raise RuntimeError(f'GPU {gpu} not exclusively idle: {info}, apps={active}')


def _logical0_uuid():
    import ctypes, uuid as _uuid
    lib = ctypes.CDLL('libcuda.so.1')
    if lib.cuInit(0) != 0:
        raise RuntimeError('cuInit failed')
    dev = ctypes.c_int()
    if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
        raise RuntimeError('cuDeviceGet failed')
    class _U(ctypes.Structure):
        _fields_ = [('bytes', ctypes.c_ubyte * 16)]
    res = _U()
    fn = getattr(lib, 'cuDeviceGetUuid_v2', lib.cuDeviceGetUuid)
    if fn(ctypes.byref(res), dev) != 0:
        raise RuntimeError('cuDeviceGetUuid failed')
    return 'GPU-' + str(_uuid.UUID(bytes=bytes(res.bytes)))


def _install_natural_eos_stop():
    """Restore natural EOS/stop_token_ids stopping in jitserve's vLLM fork."""
    from vllm.engine.output_processor.stop_checker import StopChecker
    from vllm.sequence import SequenceStatus

    def maybe_stop(self, seq, new_char_count, sampling_params, lora_req=None):
        if seq.get_output_len() < sampling_params.min_tokens:
            return
        if seq.get_len() > self._get_max_model_len(lora_req):
            seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
            return
        last = seq.get_last_token_id()
        if not sampling_params.ignore_eos and last == seq.eos_token_id:
            if new_char_count and not sampling_params.include_stop_str_in_output:
                seq.output_text = seq.output_text[:-new_char_count]
            seq.status = SequenceStatus.FINISHED_STOPPED
            seq.stop_reason = last
            return
        if last in (sampling_params.stop_token_ids or ()):
            if new_char_count and not sampling_params.include_stop_str_in_output:
                seq.output_text = seq.output_text[:-new_char_count]
            seq.status = SequenceStatus.FINISHED_STOPPED
            seq.stop_reason = last
            return
        reason = self._check_stop_strings(seq, new_char_count, sampling_params)
        if reason is not None:
            seq.status = SequenceStatus.FINISHED_STOPPED
            seq.stop_reason = reason
            return
        if seq.get_output_len() >= sampling_params.max_tokens:
            seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED

    StopChecker.maybe_stop_sequence = maybe_stop
    StopChecker._natural_generation_restored = True


def worker(gpu, study_dir, batch_size=16):
    check_gpu_idle(gpu)
    study = pathlib.Path(study_dir)
    R = study.parent
    anew = R / 'jitserve_official_anew'
    sys.path[:0] = [
        str(study),
        str(anew),
        str(anew / 'third_party/vllm'),
    ]
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.environ['VLLM_NO_USAGE_STATS'] = '1'
    os.environ['DO_NOT_TRACK'] = '1'
    actual_uuid = _logical0_uuid()
    if actual_uuid != UUIDS[gpu]:
        raise RuntimeError(f'GPU{gpu} UUID mismatch: expected {UUIDS[gpu]}, got {actual_uuid}')

    import torch
    from transformers import AutoTokenizer
    from jitserve.request_info import RequestInfo, RequestType
    from vllm import LLM, SamplingParams
    from workloads import cap_for, render_prompt, stage_prompts

    _install_natural_eos_stop()
    assert torch.cuda.device_count() == 1
    model_path = '/mnt/sda1/Meta-Llama-3.1-8B-Instruct'
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    plan = json.loads((study / 'data/fit_pool/fit_plan.json').read_text())
    jobs = [j for j in plan['jobs'] if j['fit_index'] % 2 == gpu]

    out_jsonl = study / f'data/fit_pool/fit_records_gpu{gpu}.jsonl'
    done = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec['id']] = rec
    pending = [j for j in jobs if j['fit_record_id'] not in done]
    print(f'[GPU{gpu}] total={len(jobs)} already_done={len(done)} pending={len(pending)}', flush=True)
    if not pending:
        return

    llm = LLM(
        model=model_path,
        dtype='bfloat16',
        max_model_len=8192,
        block_size=16,
        enforce_eager=True,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.90,
        swap_space=16,
        max_num_seqs=32,
        max_num_batched_tokens=2048,
        disable_log_stats=True,
    )
    engine = llm.llm_engine
    req_seq = [0]

    def run_stage_batch(prompts_in, sp_list):
        req_map = {}
        now = time.time()
        for idx, (prompt_text, sp) in enumerate(zip(prompts_in, sp_list)):
            req_seq[0] += 1
            rid_str = f'fit_gpu{gpu}_{req_seq[0]}'
            pre = engine.input_preprocessor.preprocess(prompt_text, request_id=rid_str)
            proc = engine.input_processor(pre)
            proc['mm_processor_kwargs'] = pre.get('mm_processor_kwargs')
            in_len = len(proc.get('prompt_token_ids', ()))
            if in_len + sp.max_tokens > 8192:
                raise RuntimeError(f'FIT prompt+cap exceeds 8192: {in_len}+{sp.max_tokens}')
            rinfo = RequestInfo(
                request_type=RequestType.LATENCY,
                slo_constraint=(10.0, 1.0, 1000.0),
                client_id=0,
                collection_id=0,
                deadline=1000.0,
                input_len=in_len,
                output_len=sp.max_tokens,
            )
            engine._add_processed_request(
                request_id=rid_str,
                processed_inputs=proc,
                params=sp,
                request_info=rinfo,
                arrival_time=now,
                lora_request=None,
                prompt_adapter_request=None,
            )
            req_map[rid_str] = idx
        results = [None] * len(prompts_in)
        while engine.has_unfinished_requests():
            for out in engine.step():
                if out.finished and out.request_id in req_map:
                    reason = out.outputs[0].finish_reason
                    if reason not in ('stop', 'length'):
                        raise RuntimeError(f'FIT request finished abnormally: {out.request_id} reason={reason}')
                    results[req_map[out.request_id]] = out
        assert all(r is not None for r in results)
        return results

    t0 = time.monotonic()
    with out_jsonl.open('a', buffering=1) as fh:
        for offset in range(0, len(pending), batch_size):
            batch = pending[offset:offset + batch_size]
            max_depth = max(len(j['stage_widths']) for j in batch)
            histories = {j['fit_record_id']: [] for j in batch}
            stages_rec = {j['fit_record_id']: [] for j in batch}

            for sid in range(max_depth):
                prompts_in, sp_list, meta_map = [], [], []
                for j in batch:
                    widths = j['stage_widths']
                    if sid >= len(widths):
                        continue
                    task = j['task']
                    raw_prompts = stage_prompts(task, sid, histories[j['fit_record_id']], None)
                    cap = cap_for(task, sid, 0)
                    for rid, rp in enumerate(raw_prompts):
                        prompts_in.append(render_prompt(task, rp, tok))
                        sp_list.append(SamplingParams(
                            temperature=0.0, top_p=1.0, top_k=1,
                            seed=42 + rid + sid * 100,
                            ignore_eos=False, max_tokens=cap,
                            stop_token_ids=STOP_TOKEN_IDS,
                            skip_special_tokens=True,
                        ))
                        meta_map.append((j['fit_record_id'], len(raw_prompts), rid))

                outputs = run_stage_batch(prompts_in, sp_list)
                grouped = {}
                for (fid, width, rid), out in zip(meta_map, outputs):
                    in_toks = len(out.prompt_token_ids)
                    out_toks = len(out.outputs[0].token_ids)
                    out_text = out.outputs[0].text
                    grouped.setdefault(fid, [None] * width)[rid] = (in_toks, out_toks, out_text)

                for fid, items in grouped.items():
                    histories[fid].append([x[2] for x in items])
                    stages_rec[fid].append({
                        'inputs': [x[0] for x in items],
                        'outputs': [x[1] for x in items],
                    })

            for j in batch:
                fid = j['fit_record_id']
                rec = {
                    'id': fid,
                    'domain': j['domain'],
                    'topology': j['stage_widths'],
                    'pattern': j['pattern'],
                    'stages': stages_rec[fid],
                    'source': {
                        'task_id': j['task_id'],
                        'source_id': j['source_id'],
                        'source_domain': j['source_domain'],
                        'source_dataset': j['source_dataset'],
                        'source_split': j['source_split'],
                        'public_content_sha256': j['public_content_sha256'],
                        'gpu': gpu,
                        'model': 'Meta-Llama-3.1-8B-Instruct',
                    },
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            done_cnt = len(done) + offset + len(batch)
            print(f'[GPU{gpu}] {done_cnt}/{len(jobs)} elapsed={time.monotonic() - t0:.1f}s', flush=True)


def assemble(study_dir):
    study = pathlib.Path(study_dir)
    plan = json.loads((study / 'data/fit_pool/fit_plan.json').read_text())
    by_id = {}
    for g in (0, 1):
        p = study / f'data/fit_pool/fit_records_gpu{g}.jsonl'
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    by_id[rec['id']] = rec
    expected_ids = [j['fit_record_id'] for j in plan['jobs']]
    missing = [fid for fid in expected_ids if fid not in by_id]
    if missing:
        raise RuntimeError(f'Missing {len(missing)} FIT records: {missing[:5]}')
    records = [by_id[fid] for fid in expected_ids]
    all_outputs = [x for r in records for s in r['stages'] for x in s['outputs']]
    unique_outputs = set(all_outputs)
    if not all_outputs or min(all_outputs) < 1:
        raise RuntimeError('FIT records contain empty or zero-length stage output')
    if len(unique_outputs) < 50:
        raise RuntimeError(
            f'FIT output lengths look collapsed to caps (only {len(unique_outputs)} unique values: {sorted(unique_outputs)[:10]})'
        )
    by_dom = {}
    for r in records:
        crit = sum(max(s['outputs']) for s in r['stages'])
        by_dom.setdefault(r['domain'], []).append(crit)
    for dom, vals in sorted(by_dom.items()):
        print(f'  FIT domain={dom:13s} n={len(vals)} mean_crit={sum(vals)/len(vals):.1f} min={min(vals)} max={max(vals)}')

    assets = study / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    model = {
        **DEFAULT_MODEL_META,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'record_count': len(records),
        'original_295_excluded': True,
        'original_295_retained': False,
        'records': records,
    }
    fit_path = assets / 'OURS1_FIT_MODEL.json'
    fit_path.write_text(json.dumps(model, ensure_ascii=False, indent=2) + '\n')

    blocklist = {
        'schema': 'stage97-public-fit-blocklist/v1',
        'ours1_fit_model_sha256': sha256_file(fit_path),
        'record_count': len(records),
        'original_donor_record_count': 0,
        'task_ids': sorted({r['source']['task_id'] for r in records}),
        'source_ids': sorted({r['source']['source_id'] for r in records}),
        'public_content_sha256s': sorted({r['source']['public_content_sha256'] for r in records}),
        'records': [
            {
                'record_id': r['id'],
                'domain': r['domain'],
                'topology': r['topology'],
                'task_id': r['source']['task_id'],
                'source_id': r['source']['source_id'],
                'source_dataset': r['source']['source_dataset'],
                'source_split': r['source']['source_split'],
                'public_content_available': True,
                'public_content_sha256': r['source']['public_content_sha256'],
            }
            for r in records
        ],
    }
    (assets / 'FIT_BLOCKLIST.json').write_text(json.dumps(blocklist, ensure_ascii=False, indent=2) + '\n')
    print(f'Assembled {len(records)} FIT records -> {fit_path} (sha256={blocklist["ours1_fit_model_sha256"]})')


def launch_dual(study_dir, batch_size=16):
    for g in (0, 1):
        check_gpu_idle(g)
    study = pathlib.Path(study_dir)
    R = study.parent
    anew = R / 'jitserve_official_anew'
    support_deps = '/mnt/sda1/xuetianyou-a40/agent-dispatch-experiments/idea1_continuity/idea3_finite_h4_confirm_gpu01_20261018T114337Z_resume_v1/deps'
    lib_path = pathlib.Path(
        '/mnt/sda1/xuetianyou-a40/agent-dispatch-experiments/slo_declaration_robustness/'
        'gpu_closed_loop_20261013T122407Z_v1/BUILD_ENV_V4.json'
    )
    lib = json.loads(lib_path.read_text())
    env = {
        **os.environ,
        'LD_LIBRARY_PATH': lib['LD_LIBRARY_PATH'],
        'PATH': lib['PATH'],
        'CUDA_HOME': lib['CUDA_HOME'],
        'PYTHONPATH': os.pathsep.join([str(study), str(anew), str(anew / 'third_party/vllm'), support_deps]),
        'PYTHONDONTWRITEBYTECODE': '1',
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'VLLM_NO_USAGE_STATS': '1',
        'DO_NOT_TRACK': '1',
        'PYTHONUNBUFFERED': '1',
    }
    procs = {}
    logs = []
    for g in (0, 1):
        lp = (study / f'data/fit_pool/fit_gpu{g}.log').open('w')
        logs.append(lp)
        child_env = {**env, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(g)}
        cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), 'worker',
               '--gpu', str(g), '--study', str(study), '--batch-size', str(batch_size)]
        procs[g] = subprocess.Popen(cmd, env=child_env, cwd=str(study), stdout=lp,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Started FIT worker GPU{g} pid={procs[g].pid}', flush=True)
    while any(p.poll() is None for p in procs.values()):
        counts = {}
        for g in (0, 1):
            jp = study / f'data/fit_pool/fit_records_gpu{g}.jsonl'
            counts[g] = sum(1 for ln in jp.read_text().splitlines() if ln.strip()) if jp.exists() else 0
        print(f'FIT progress: GPU0={counts[0]}/512 GPU1={counts[1]}/512 rc={ {g: p.poll() for g, p in procs.items()} }', flush=True)
        time.sleep(15)
    for lp in logs:
        lp.close()
    bad = {g: p.returncode for g, p in procs.items() if p.returncode != 0}
    if bad:
        raise RuntimeError(f'FIT worker failed: {bad}')
    assemble(study_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('worker', 'assemble', 'launch'))
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--study', required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.gpu, args.study, args.batch_size)
    elif args.action == 'assemble':
        assemble(args.study)
    else:
        launch_dual(args.study, args.batch_size)
