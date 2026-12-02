"""Natural reference generation and frozen real-trace replay with strict cutoff for stage97."""
import asyncio
import copy
import json
import os
from pathlib import Path
import sys
import time

from runtime_limits import configure_descriptors, connector, joined_stage

KINDS = ('deepresearch', 'math', 'bbh', 'pubmedqa')


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def build_payload(task, job, phase, prompt, input_len, cap, widths, start,
                  served_time=0., target=None, state=''):
    if phase not in ('warmup', 'main'):
        raise ValueError('Unknown chain phase')
    cid = job['collection_id']
    sid = job['stage_id']
    rid = job['request_id']
    online = phase == 'main'
    request_info = {
        'collection_id': cid, 'stage_id': sid, 'request_id': rid, 'request_type': 2,
        'state': state, 'prompt': prompt, 'input_len': input_len, 'output_len': 1024,
        'deadline': job['received_slo'][2], 'chain_domain': task['domain'],
        'chain_task_id': task['id'], 'chain_online_learning': online,
    }
    payload = {
        'request_info': request_info, 'slo_constraint': job['received_slo'],
        'num_stages': len(widths), 'requests_per_stage': list(widths),
        'chain_domain': task['domain'], 'chain_task_id': task['id'],
        'chain_online_learning': online, 'warmup': phase == 'warmup',
        'chain_warmup': phase == 'warmup', 'chain_censored': False,
        'sampling_params': {
            'temperature': 0., 'top_p': 1., 'top_k': 1, 'seed': 42 + rid + sid * 100,
            'ignore_eos': False, 'max_tokens': cap, 'n': 1,
            'stop_token_ids': list(job['stop_token_ids']), 'skip_special_tokens': True,
        },
        'client_id': 900000 if phase == 'warmup' else 0,
        'served_time': served_time, 'start_monotonic': start, 'stream': True,
    }
    if target is not None:
        if not isinstance(target, int) or isinstance(target, bool) or not 1 <= target <= cap:
            raise ValueError('Frozen target must be an actual positive length bounded by cap')
        payload['sampling_params']['target_output_length'] = target
    return payload


def _load_prepared(root, split):
    public = {}
    answers = {}
    for kind in KINDS:
        public[kind] = {}
        answers[kind] = {}
        for current in {split, 'warmup'}:
            path = root / 'data/prepared' / (kind + '_' + current + '.json')
            if not path.is_file():
                continue
            for task in json.loads(path.read_text()):
                if task['id'] in public[kind] and public[kind][task['id']] != task:
                    raise RuntimeError('Conflicting duplicate task ID')
                public[kind][task['id']] = task
            answer_path = root / 'data/prepared' / (kind + '_' + current + '_answers.json')
            if answer_path.is_file():
                answers[kind].update(json.loads(answer_path.read_text()))
    return public, answers


async def main(case_path, output_path):
    import aiohttp
    from transformers import AutoTokenizer
    from client import StreamParser
    from workloads import (stage_prompts, sha, score, stage_widths, cap_for,
                           render_prompt, state_for)

    case, output = Path(case_path), Path(output_path)
    protocol = json.loads((case / 'PROTOCOL.json').read_text())
    work = json.loads((case / 'WORKLOAD.json').read_text())
    descriptor_budget = configure_descriptors()
    data_root = Path(protocol['study_root'])
    mode = protocol['mode']
    windowed = mode in ('smoke', 'formal', 'ablation')
    replay = protocol['workflow_mode'] == 'frozen_replay'
    horizon = float(protocol['cutoff_seconds'])
    arm = protocol['runtime_arm']
    tokenizer = AutoTokenizer.from_pretrained(protocol['model_path'], local_files_only=True)
    public, gold = _load_prepared(data_root, protocol['data_split'])
    requests = (output / 'DYNAMIC_REQUESTS.jsonl').open('x', buffering=1024 * 1024)
    events = (output / 'WORKFLOW_EVENTS.jsonl').open('x', buffering=1024 * 1024)
    tools_stream = (output / 'TOOL_EVENTS.jsonl').open('x', buffering=1024 * 1024)
    roots = {}
    all_rows = []
    errors = []
    origin = cutoff = None
    closed = False
    pending = []
    transport = {'descriptor_budget': descriptor_budget, 'connector_limit': 0,
                 'force_close': True, 'automatic_retries': 0, 'submitted': 0,
                 'active': 0, 'peak_active': 0, 'finished': 0, 'cancelled': 0,
                 'technical_errors': 0}
    fd_stream = (output / 'TRANSPORT_SAMPLES.jsonl').open('x')
    sampler_stop = asyncio.Event()

    async def sample_transport():
        while not sampler_stop.is_set():
            row = {'monotonic': time.perf_counter(), 'open_fds': len(list(Path('/proc/self/fd').iterdir())),
                   'active_http': transport['active'], 'submitted': transport['submitted'],
                   'peak_active': transport['peak_active']}
            fd_stream.write(json.dumps(row) + '\n')
            fd_stream.flush()
            try:
                await asyncio.wait_for(sampler_stop.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass

    fd_task = asyncio.create_task(sample_transport())

    def emit(handle, row):
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()

    def check(phase):
        if windowed and phase == 'main' and (closed or time.perf_counter() >= cutoff):
            raise asyncio.CancelledError()

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5400),
                                     connector=connector()) as session:
        async def root(job, phase):
            task = public[job['kind']][job['task_id']]
            kind = task['kind']
            widths = [len(stage) for stage in task['replay_stages']] if replay else list(stage_widths(task))
            cid = job['collection_id']
            start = time.perf_counter()
            history = []
            tools = {}
            row = {'phase': phase, 'collection_id': cid, 'task_id': task['id'], 'kind': kind,
                   'domain': task['domain'], 'source_domain': task.get('source_domain', task['domain']),
                   'received_slo': job['received_slo'], 'stage_widths': widths,
                   'arrival_offset_seconds': start - origin if phase == 'main' and origin is not None else None,
                   'planned_arrival_offset_seconds': job.get('arrival_offset_seconds'),
                   'start_monotonic': start, 'end_monotonic': None, 'status': 'RUNNING',
                   'stages': [], 'score': None, 'complete_chain': False,
                   'chain_online_learning': phase == 'main'}
            if phase == 'main':
                roots[cid] = row
            try:
                for sid, width in enumerate(widths):
                    check(phase)
                    if replay:
                        frozen_stage = task['replay_stages'][sid]
                        if len(frozen_stage) != width:
                            raise RuntimeError('Frozen stage width mismatch')
                        prompts = [entry['prompt'] for entry in frozen_stage]
                    else:
                        prompts = stage_prompts(task, sid, history, tools)
                    if len(prompts) != width:
                        raise RuntimeError('Stage width mismatch')
                    stage_row = {'stage_id': sid, 'start_monotonic': time.perf_counter(), 'requests': []}
                    row['stages'].append(stage_row)
                    if sid == 0:
                        parents = []
                    elif replay:
                        parents = [entry['source_output_sha256'] for entry in task['replay_stages'][sid - 1]]
                    else:
                        parents = [sha(text) for text in history[sid - 1]]

                    async def request(rid, text):
                        check(phase)
                        frozen = task['replay_stages'][sid][rid] if replay else None
                        prompt = text if replay else render_prompt(task, text, tokenizer)
                        cap = frozen['generation_cap'] if replay else cap_for(task, sid, rid)
                        target = frozen['output_tokens'] if replay else None
                        ids = tokenizer.encode(prompt)
                        if len(ids) + cap > 8192:
                            raise RuntimeError('Context bound exceeded; no truncation allowed')
                        state = frozen.get('state', state_for(task, sid, rid)) if replay else state_for(task, sid, rid)
                        st = time.perf_counter()
                        parser = StreamParser(prompt)
                        rr = {'phase': phase, 'kind': kind, 'domain': task['domain'],
                              'source_domain': task.get('source_domain', task['domain']),
                              'collection_id': cid, 'stage_id': sid, 'request_id': rid,
                              'task_id': task['id'], 'chain_domain': task['domain'],
                              'chain_task_id': task['id'], 'chain_online_learning': phase == 'main',
                              'start_monotonic': st, 'end_monotonic': None, 'prompt': prompt,
                              'prompt_sha256': sha(prompt), 'prompt_tokens': len(ids),
                              'generation_cap': cap, 'parent_output_sha256': parents,
                              'parent_mode': 'frozen_reference' if replay else 'actual_outputs',
                              'status': 'RUNNING', 'generated_text': '',
                              'replay_target_tokens': target}
                        stage_row['requests'].append(rr)
                        emit(requests, {key: value for key, value in rr.items()
                                        if key not in ('end_monotonic', 'status', 'generated_text')})
                        payload_job = {**job, 'stage_id': sid, 'request_id': rid,
                                       'stop_token_ids': protocol['generation']['stop_token_ids']}
                        payload = build_payload(task, payload_job, phase, prompt, len(ids), cap,
                                                widths, st, served_time=st - start, target=target, state=state)
                        try:
                            check(phase)
                            transport['submitted'] += 1
                            transport['active'] += 1
                            transport['peak_active'] = max(transport['peak_active'], transport['active'])
                            rr['http_attempt_started'] = True
                            url = 'http://127.0.0.1:' + str(protocol['http_ports'][arm]) + '/generate'
                            async with session.post(url, json=payload) as response:
                                if response.status != 200:
                                    raise RuntimeError('HTTP ' + str(response.status) + ' ' + (await response.text())[:300])
                                async for chunk in response.content.iter_any():
                                    parser.feed(chunk, time.perf_counter())
                            result = parser.finish()
                            textout = result['text'][0]
                            if not textout.startswith(prompt):
                                raise RuntimeError('Response prompt prefix mismatch')
                            rr.update(status='COMPLETE', generated_text=textout[len(prompt):],
                                      server_ttft=result.get('ttft'), server_tbt=result.get('tbt', []),
                                      first_text_monotonic=parser.first_text)
                            rr['format_error'] = not bool(rr['generated_text'].strip())
                            check(phase)
                            transport['finished'] += 1
                        except asyncio.CancelledError:
                            rr['status'] = 'CENSORED_AT_WINDOW_END'
                            transport['cancelled'] += 1
                            raise
                        except Exception as error:
                            stamp = time.perf_counter()
                            rr['error_monotonic'] = stamp
                            rr['error'] = repr(error)
                            if windowed and phase == 'main' and stamp >= cutoff:
                                rr['status'] = 'CENSORED_AT_WINDOW_END'
                                transport['cancelled'] += 1
                                raise asyncio.CancelledError() from error
                            rr['status'] = 'TECHNICAL_ERROR'
                            transport['technical_errors'] += 1
                            errors.append({'phase': phase, 'collection_id': cid, 'stage_id': sid,
                                           'request_id': rid, 'monotonic': stamp, 'error': repr(error)})
                            error.workflow_observed_monotonic = stamp
                            error.workflow_logged = True
                            raise
                        finally:
                            if rr.get('http_attempt_started'):
                                transport['active'] -= 1
                            rr['end_monotonic'] = time.perf_counter()
                            rr['output_sha256'] = sha(rr['generated_text'])
                            emit(events, {'event': 'request_terminal',
                                          **{key: value for key, value in rr.items() if key != 'prompt'}})
                        return rr['generated_text']

                    values = await joined_stage(request(rid, text) for rid, text in enumerate(prompts))
                    history.append(values)
                    stage_row['end_monotonic'] = time.perf_counter()
                check(phase)
                if not replay:
                    row['score'] = score(task, gold[kind].get(task['id']), history, None)
                row['status'] = 'COMPLETE'
                row['complete_chain'] = True
            except asyncio.CancelledError:
                row['status'] = 'CENSORED_AT_WINDOW_END'
            except Exception as error:
                stamp = getattr(error, 'workflow_observed_monotonic', time.perf_counter())
                if windowed and phase == 'main' and stamp >= cutoff:
                    row['status'] = 'CENSORED_AT_WINDOW_END'
                else:
                    row.update(status='TECHNICAL_ERROR', error=repr(error))
                    if not getattr(error, 'workflow_logged', False):
                        errors.append({'phase': phase, 'collection_id': cid,
                                       'monotonic': stamp, 'error': repr(error)})
            finally:
                row['end_monotonic'] = time.perf_counter()
                row['history'] = history
                row['tools'] = tools
                all_rows.append(row)
                emit(events, {'event': 'root_terminal', 'phase': phase, 'collection_id': cid,
                              'kind': kind, 'domain': task['domain'], 'status': row['status'],
                              'complete_chain': row['complete_chain'], 'monotonic': row['end_monotonic']})
            return row

        try:
            for job in work.get('warmup', []):
                result = await root(job, 'warmup')
                if result['status'] != 'COMPLETE':
                    raise RuntimeError('Warmup pipeline failed')
            if work.get('warmup'):
                dump(output / 'WARMUP_GATE.json', {
                    'gate': 'PASS', 'roots': len(work['warmup']), 'real_outputs': True,
                    'chain_online_learning': False, 'online_donor_eligible': False,
                })
            origin = time.perf_counter()
            cutoff = origin + horizon
            dump(output / 'MAIN_START.json', {
                'origin_monotonic': origin, 'cutoff_monotonic': cutoff, 'window_seconds': horizon,
                'jobs': len(work['main']), 'no_drain': windowed, 'mode': mode,
                'online_donor_before_main_required_empty': protocol['experiment_method'] == 'Ours1',
            })
            if not windowed:
                semaphore = asyncio.Semaphore(int(protocol.get('reference_concurrency', 16)))

                async def bounded(job):
                    async with semaphore:
                        return await root(job, 'main')

                pending = [asyncio.create_task(bounded(job)) for job in work['main']]
                await asyncio.wait_for(asyncio.gather(*pending), timeout=horizon)
                if len(roots) != len(work['main']) or any(row['status'] != 'COMPLETE' for row in roots.values()):
                    raise RuntimeError('Reference generation must complete every reference root')
                closed = True
            else:
                async def produce():
                    for job in work['main']:
                        await asyncio.sleep(max(0., origin + job['arrival_offset_seconds'] - time.perf_counter()))
                        if closed or time.perf_counter() >= cutoff:
                            break
                        pending.append(asyncio.create_task(root(job, 'main')))

                producer = asyncio.create_task(produce())
                await asyncio.sleep(max(0., cutoff - time.perf_counter()))
                closed = True
                dump(output / 'CLIENT_CUTOFF_SNAPSHOT.json', {
                    'origin_monotonic': origin, 'cutoff_monotonic': cutoff,
                    'actual_stop_monotonic': time.perf_counter(), 'window_seconds': horizon,
                    'planned_roots': len(work['main']), 'arrived_roots': len(roots),
                    'roots': copy.deepcopy(list(roots.values())), 'errors': errors, 'no_drain': True,
                })
                producer.cancel()
                for task in pending:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(producer, *pending, return_exceptions=True)
            dump(output / 'CLIENT_DONE.json', {
                'mode': mode, 'complete': True, 'no_drain': windowed,
                'arrived_roots': len(roots), 'errors': errors,
                'all_tasks_stopped': all(task.done() for task in pending),
                'all_reference_roots_complete': not windowed and all(
                    row['status'] == 'COMPLETE' for row in roots.values()),
            })
            if errors:
                raise RuntimeError('Technical workflow errors; preserve attempt')
        finally:
            for task in pending:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            dump(output / 'ROOT_RESULTS.json', all_rows)
            for handle in (requests, events, tools_stream):
                handle.close()
            sampler_stop.set()
            await fd_task
            fd_stream.close()
            dump(output / 'TRANSPORT_DIAGNOSTICS.json', transport)


if __name__ == '__main__':
    asyncio.run(main(*sys.argv[1:3]))
