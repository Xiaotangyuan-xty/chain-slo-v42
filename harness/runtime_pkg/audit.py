"""Independent CPU audit of technical evidence and actual window metrics for stage97."""
import collections
import json
from pathlib import Path
import sys

from prepare_remote import DOMAINS, KINDS, TOPOLOGIES, read, dump, sha


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def key(row):
    return row['phase'], row['collection_id'], row['stage_id'], row['request_id']


def observed_event_metrics(output):
    output = Path(output)
    online = rows(output / 'ONLINE_DONOR_EVENTS.jsonl')
    cold = rows(output / 'COLD_START_EVENTS.jsonl')
    return {
        'online_events': len(online),
        'online_inserts': sum(row.get('event') == 'insert' for row in online),
        'online_evictions': sum(row.get('event') == 'evict' for row in online),
        'cold_start_events': len(cold),
        'covered_events': sum(row.get('event') == 'covered' for row in cold),
        'covered_topologies': len({json.dumps(row.get('topology'), sort_keys=True)
                                   for row in cold if row.get('event') == 'covered'}),
        'probe_starts': sum(row.get('event') == 'probe_start' for row in cold),
        'probe_finishes': sum(row.get('event') == 'probe_finish' for row in cold),
        'probe_finished_normally': sum(row.get('event') == 'probe_finish'
                                       and row.get('reason') == 'finished' for row in cold),
    }


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def resolve_attempt(case):
    case = Path(case)
    pointer = case / 'LAST_CONTROLLER_ATTEMPT.json'
    if pointer.is_file():
        return case / 'attempts' / read(pointer)['attempt']
    return case / 'attempts/RUN_01'


def _tasks(protocol):
    root = Path(protocol['study_root']) / 'data/prepared'
    result = {}
    for kind in KINDS:
        for split in {protocol['data_split'], 'warmup'}:
            path = root / (kind + '_' + split + '.json')
            if not path.is_file():
                continue
            for task in read(path):
                if task['id'] in result and result[task['id']] != task:
                    raise RuntimeError('Conflicting prepared task ID')
                result[task['id']] = task
    return result


def _coverage(samples, origin, cutoff):
    stamps = [row['monotonic'] for row in samples]
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return {'gate': 'PASS' if stamps and stamps[0] <= origin + 6
            and stamps[-1] >= cutoff - 6 and max(gaps, default=0.) <= 15 else 'FAIL',
            'samples': len(stamps), 'first': stamps[0] if stamps else None,
            'last': stamps[-1] if stamps else None, 'maximum_gap_seconds': max(gaps, default=None)}


def _topology_balanced(counts_by_pair, n):
    n_domain = n // len(DOMAINS)
    for domain in DOMAINS:
        topos = TOPOLOGIES[domain]
        k = len(topos)
        q, rem = divmod(n_domain, k)
        expected = [q] * (k - rem) + [q + 1] * rem
        actual = sorted(counts_by_pair[(domain, top)] for top in topos)
        if actual != expected:
            return False
    return True


def _audit_ours1(case, output, runtime_receipt, main, requests, engine):
    runtime = read(output / 'OURS1_RUNTIME.json')
    decisions = rows(output / 'OURS1_DECISIONS.jsonl')
    frozen_only = bool(runtime.get('frozen_fit_only'))
    online = rows(output / 'ONLINE_DONOR_EVENTS.jsonl')
    cold = rows(output / 'COLD_START_EVENTS.jsonl')
    counts = runtime.get('decision_log', {})
    checks = {
        'ours1_runtime_identity': runtime.get('version') == 'Ours1'
            and runtime_receipt.get('candidate_receipt', {}).get('version') == 'Ours1',
        'ours1_no_decision_log_drop': counts.get('queued') == counts.get('written') == len(decisions)
            and counts.get('dropped') == counts.get('writer_errors') == 0
            and runtime.get('decision_drop_count') == 0,
        'ours1_decision_log_async_bounded': runtime.get('decision_writer') == 'async_queue_4096_batch_256_flush_1s',
        'ours1_online_initially_empty': runtime.get('online_state_loaded') is False,
        'ours1_decisions_observed': len(decisions) > 0,
    }
    if not frozen_only:
        checks['ours1_online_and_cold_logs_synchronous'] = runtime.get('online_cold_writer') == 'synchronous_flush'
        checks['ours1_cold_start_log_present'] = (output / 'COLD_START_EVENTS.jsonl').is_file()
    else:
        checks['ours1_frozen_fit_only'] = (
            runtime.get('online_learning') is False
            and runtime.get('cold_start_probing') is False
            and not online and not cold)
    source_hashes = runtime.get('source_hashes', {})
    checks['ours1_runtime_source_hashes_exact'] = bool(source_hashes) and all(
        sha(case / 'candidate_source/programs/ours1' / name) == digest
        for name, digest in source_hashes.items())
    fit_asset = case / 'candidate_source/assets/OURS1_FIT_MODEL.json'
    fit_data = read(fit_asset) if fit_asset.is_file() else {}
    ablation_cfg = runtime.get('ablation_config') or {}
    masked_widths = {tuple(int(w) for w in item)
                     for item in (ablation_cfg.get('masked_widths') or ())}
    fit_topos = {
        (r.get('domain'), len(r.get('stages', [])), tuple(len(s['outputs']) for s in r.get('stages', [])))
        for r in fit_data.get('records', [])
        if tuple(len(s['outputs']) for s in r.get('stages', [])) not in masked_widths
    }
    checks['ours1_fit_asset_bound'] = fit_asset.is_file() and (
        runtime.get('fit_sha256') == sha(fit_asset)
        and runtime.get('fit', {}).get('sha256') == sha(fit_asset))
    has_cold_topology = any(
        (row['domain'], len(row['stage_widths']), tuple(row['stage_widths'])) not in fit_topos
        for row in main
    )
    if has_cold_topology and not frozen_only:
        if ablation_cfg.get('enable_cold_probes', True):
            checks['ours1_cold_probe_completed'] = (
                any(event.get('event') == 'probe_start' for event in cold)
                and any(event.get('event') == 'probe_finish' and event.get('reason') == 'finished' for event in cold)
            )
            checks['ours1_topology_coverage_observed'] = any(event.get('event') == 'covered' for event in cold)
        else:
            checks['ours1_cold_probes_disabled_as_configured'] = not any(
                event.get('event') == 'probe_start' for event in cold)
    else:
        checks['ours1_fit_record_count'] = runtime.get('fit_record_count') == len(fit_data.get('records', [])) >= 1024

    by_cid = {row['collection_id']: row for row in main}
    valid_inserts = True
    complete_only = True
    seen_ids = set()
    inserted = 0
    evicted = 0
    for event in online:
        if event.get('event') == 'evict':
            evicted += 1
            valid_inserts = valid_inserts and event.get('online_id') in seen_ids
            continue
        if event.get('event') != 'insert':
            valid_inserts = False
            continue
        inserted += 1
        online_id = event.get('online_id')
        if online_id in seen_ids:
            valid_inserts = False
        seen_ids.add(online_id)
        record = event.get('record', {})
        source = record.get('source', {})
        cid = source.get('collection_id')
        root = by_cid.get(cid)
        if root is None or root['status'] != 'COMPLETE' or not root.get('complete_chain'):
            complete_only = False
            continue
        if source.get('task_id') != root['task_id'] or record.get('domain') != root['domain']:
            valid_inserts = False
        stages = record.get('stages', [])
        if len(stages) != len(root['stages']):
            valid_inserts = False
            continue
        for sid, stage in enumerate(stages):
            expected = sorted(root['stages'][sid]['requests'], key=lambda row: row['request_id'])
            declared = [requests[key(row)]['prompt_tokens'] for row in expected]
            actual = [engine[key(row)]['output_tokens'] for row in expected]
            if stage.get('inputs') != declared or stage.get('outputs') != actual:
                valid_inserts = False
            if len(stage.get('inputs', [])) != root['stage_widths'][sid] \
                    or len(stage.get('outputs', [])) != root['stage_widths'][sid]:
                valid_inserts = False
    final_records = sum(row.get('records', 0) for row in runtime.get('online_stats', []))
    online_enabled = (not frozen_only) and ablation_cfg.get('enable_online_learning', True)
    checks['ours1_only_complete_main_chains_enter_online'] = (
        (complete_only and inserted > 0) if online_enabled
        else (complete_only and inserted == 0))
    checks['ours1_donor_stage_member_values_recomputed'] = valid_inserts
    checks['ours1_online_insert_evict_balance'] = final_records == inserted - evicted
    checks['ours1_no_warmup_or_preMAIN_donor'] = all(
        event.get('record', {}).get('source', {}).get('collection_id') in by_cid
        for event in online if event.get('event') == 'insert') and runtime.get('online_state_loaded') is False
    checks['ours1_runtime_final_scheduler_attached'] = bool(runtime.get('schedulers'))
    observed = observed_event_metrics(output)
    return checks, {**observed, 'decision_events': len(decisions),
                    'online_inserts': inserted, 'online_evictions': evicted}


def audit(case_path, expected_mode=None, raise_on_fail=True):
    case = Path(case_path)
    protocol = read(case / 'PROTOCOL.json')
    mode = protocol['mode']
    if expected_mode is not None and mode != expected_mode:
        raise ValueError('Audit mode does not match case mode')
    if mode not in ('reference_generation', 'smoke', 'formal', 'ablation'):
        raise ValueError('Capacity uses CAPACITY.json; workload audit requires a client case')
    output = resolve_attempt(case)
    reference = mode == 'reference_generation'
    replay = protocol['workflow_mode'] == 'frozen_replay'
    controller = read(output / 'CONTROLLER_RECEIPT.json')
    taskmap = _tasks(protocol)
    all_roots = read(output / 'ROOT_RESULTS.json')
    main = [row for row in all_roots if row['phase'] == 'main']
    request_rows = rows(output / 'DYNAMIC_REQUESTS.jsonl')
    requests = {key(row): row for row in request_rows}
    common = read(output / 'common_audit_summary.json')
    engine = {key(row): row for row in common['requests']}
    start = read(output / 'MAIN_START.json')
    origin = start['origin_monotonic']
    cutoff = start['cutoff_monotonic']
    horizon = float(protocol['cutoff_seconds'])
    work = read(case / 'WORKLOAD.json')
    suite = read(case / 'SUITE_SPEC.json')
    runtime_receipt = read(output / 'COMPARISON_SUITE_RUNTIME.json')
    natural = read(output / 'NATURAL_GENERATION_ADAPTER.json')
    transport = read(output / 'TRANSPORT_DIAGNOSTICS.json')
    method = protocol['experiment_method']
    runtime_method = protocol['candidate_version']
    workflow_events = rows(output / 'WORKFLOW_EVENTS.jsonl')
    request_terminals = [row for row in workflow_events
                         if row.get('event') == 'request_terminal']

    checks = {
        'controller_and_cleanup': controller['gate'] == 'PASS' and controller['gpu_released'],
        'correct_physical_GPU': common['device']['physical_gpu_index'] == protocol['resources']['physical_gpu_index']
            and common['device']['actual_uuid'] == protocol['resources']['gpu_uuid'],
        'same_measured_B': common['resources']['gpu_blocks'] == protocol['resources']['num_gpu_blocks_override'],
        'native_executor': common['resources']['native_executor'],
        'no_technical_errors': not read(output / 'CLIENT_DONE.json')['errors'],
        'contexts_within_8192': all(row['prompt_tokens'] + row['generation_cap'] <= 8192 for row in request_rows),
        'no_duplicate_request_keys': len(requests) == len(request_rows),
        'model_native_terminators': all(set(row['generation']['stop_token_ids']) == set(protocol['generation']['stop_token_ids'])
            and row['generation']['skip_special_tokens'] and not row['generation']['ignore_eos']
            for row in engine.values()),
        'actual_prompts_match_submissions': all(k in requests and row['prompt_sha256'] == requests[k]['prompt_sha256']
            for k, row in engine.items()),
        'actual_prompt_token_counts_match': all(not row['finished'] or row['prompt_tokens'] == requests[k]['prompt_tokens']
            for k, row in engine.items()),
        'method_and_scheduler_identity': runtime_receipt['method'] == runtime_method
            and suite['method'] == runtime_method and suite['release'] == runtime_method
            and runtime_receipt['candidate_scheduler_installed'] == (runtime_method == 'Ours1')
            and bool(runtime_receipt['schedulers'])
            and all(row['type'] == suite['expected_scheduler'] for row in runtime_receipt['schedulers']),
        'candidate_hash_contract': runtime_receipt['frozen_candidate_modules_exact']
            and (runtime_method != 'Ours1' or runtime_receipt['candidate_modules_loaded']),
        'CPU_swap_exactly1GiB': common['resources']['swap_space_bytes'] == 1073741824,
        'model_configuration': common['resources']['block_size'] == 16
            and common['resources']['max_num_seqs'] == 32
            and common['resources']['max_num_batched_tokens'] == 2048
            and common['resources']['max_model_len'] == 8192
            and common['resources']['enable_chunked_prefill']
            and common['resources']['enforce_eager'],
        'natural_or_frozen_stop_path': (natural['natural_calls'] > 0 and natural['explicit_target_calls'] == 0
            if reference else natural['natural_calls'] == 0 and natural['explicit_target_calls'] > 0)
            and not natural['frozen_policy_changed'],
        'descriptor_budget_inherited': all(row['fd_soft_limit'] >= 65536 for row in controller['processes'])
            and transport['descriptor_budget']['after_soft'] >= 65536,
        'unthrottled_nonreused_transport': transport['connector_limit'] == 0 and transport['force_close']
            and transport['automatic_retries'] == 0 and transport['active'] == 0,
        'exclusive_GPU_preflight': not protocol['coexistence_allowed'] and not protocol['external_coexistence_allowed']
            and all(read(output / name)['gate'] == 'PASS' for name in
                    ('GPU_IDLE_PREFLIGHT.json', 'GPU_IDLE_STARTUP_SLOT.json', 'GPU_IDLE_SERVER_LAUNCH.json')),
        'owned_process_identities_bound': all(row.get('stable_nonempty_argv') and row.get('exact_launch_argv_verified')
            and row.get('actual_cuda_mask_verified') and row['argv'] == row['expected_argv']
            for row in controller['processes']) and controller['external_processes_not_signaled'],
        'control_ports_outside_ephemeral_range': read(output / 'CONTROL_PORT_PREFLIGHT.json')['gate'] == 'PASS'
            and read(output / 'CONTROL_PORT_PREFLIGHT.json')['outside_ephemeral_range'],
        'chain_online_flags': all(row['chain_online_learning'] == (row['phase'] == 'main')
            and row['chain_domain'] == row['domain'] and row['chain_task_id'] == row['task_id']
            for row in request_rows),
        'all_request_terminals_logged': len(request_terminals) == len(request_rows),
        'asset_preflight': read(output / 'ASSET_PREFLIGHT.json')['gate'] == 'PASS',
    }
    if runtime_method in ('A', 'Ours1'):
        shared = read(output / 'SHARED_PREDICTION_RUNTIME.json')
        checks['same_common_QRF'] = (
            shared['version'] == runtime_receipt['shared_prediction']['version'] == 'shared_framed_dynamic_prediction_anew_v2'
            and shared['protocol'] == protocol['predictor_protocol']
            and shared['QRF_weights_changed'] is False
            and shared.get('conditional_refinement_supported') is True
            and runtime_receipt['common_hashes'] == {
                name: sha(case / name) for name in runtime_receipt['common_hashes']
            }
        )
    else:
        checks['capacity_QRF_disabled'] = False

    bad = []
    complete = [row for row in main if row['status'] == 'COMPLETE' and row['end_monotonic'] < cutoff]
    for root in all_roots:
        task = taskmap[root['task_id']]
        for stage in root['stages']:
            sid = stage['stage_id']
            previous = root['stages'][sid - 1] if sid else None
            for request in stage['requests']:
                k = key(request)
                submitted = requests.get(k)
                if submitted is None:
                    bad.append([k, 'missing submission'])
                    continue
                if previous:
                    expected_parents = ([row['source_output_sha256'] for row in task['replay_stages'][sid - 1]]
                        if replay else [row['output_sha256'] for row in
                                        sorted(previous['requests'], key=lambda row: row['request_id'])])
                    if submitted['parent_output_sha256'] != expected_parents:
                        bad.append([k, 'parent provenance'])
                    if request['start_monotonic'] < max(row['end_monotonic'] for row in previous['requests']):
                        bad.append([k, 'stage barrier'])
                if request['status'] == 'COMPLETE' and k not in engine:
                    bad.append([k, 'missing native engine evidence'])
                if replay:
                    frozen = task['replay_stages'][sid][request['request_id']]
                    if submitted['prompt'] != frozen['prompt'] or submitted['generation_cap'] != frozen['generation_cap']:
                        bad.append([k, 'frozen prompt/cap mismatch'])
                    if k in engine and engine[k]['generation']['target_output_length'] != frozen['output_tokens']:
                        bad.append([k, 'missing exact replay target'])
                    if k in engine and engine[k]['finished'] and engine[k]['output_tokens'] != frozen['output_tokens']:
                        bad.append([k, 'actual replay length mismatch'])
                elif k in engine and engine[k]['generation']['target_output_length'] is not None:
                    bad.append([k, 'natural generation received target'])
    checks['parent_provenance_and_stage_barriers'] = not bad
    checks['frozen_prompt_cap_and_actual_lengths' if replay else 'natural_parent_no_target'] = not bad
    planned = {row['collection_id']: row for phase in ('warmup', 'main')
               for row in work.get(phase, [])}
    checks['selected_tasks_and_SLO'] = all(row['collection_id'] in planned
        and row['task_id'] == planned[row['collection_id']]['task_id']
        and row['received_slo'] == [2. * (row['collection_id'] % 4 + 1),
                                   .1 * (row['collection_id'] % 4 + 1),
                                   20. * (row['collection_id'] % 4 + 1)]
        for row in all_roots)
    if work.get('warmup'):
        checks['warmup_complete_and_not_online'] = read(output / 'WARMUP_GATE.json')['gate'] == 'PASS'
        checks['warmup_complete_and_not_online'] &= not read(output / 'WARMUP_GATE.json')['chain_online_learning']
        checks['warmup_complete_and_not_online'] &= all(row['status'] == 'COMPLETE' for row in all_roots
                                                        if row['phase'] == 'warmup')
    if reference:
        checks['reference_method_is_A'] = method == runtime_method == 'A' and not runtime_receipt['candidate_modules_loaded']
        checks['reference_all_complete'] = len(complete) == len(work['main']) == len(main)
        checks['reference_bounded_concurrency_contract'] = protocol.get('reference_concurrency', 16) == 16
        checks['reference_never_enters_online_donor'] = not (output / 'ONLINE_DONOR_EVENTS.jsonl').exists() \
            or not (output / 'ONLINE_DONOR_EVENTS.jsonl').read_text().strip()
    else:
        snapshot = read(output / 'CLIENT_CUTOFF_SNAPSHOT.json')
        server_cutoff = read(output / 'WINDOW_SERVER_CUTOFF.json')
        executions = rows(output / 'EXECUTOR_EVENTS.jsonl')
        expected_h = 1800. if mode in ('formal', 'ablation') else 300.
        checks.update({
            'exact_contract_window': horizon == expected_h and cutoff - origin == expected_h,
            'all_expected_roots_arrived': len(main) == len(work['main']) == snapshot['arrived_roots'],
            'no_model_call_started_at_or_after_H': all(row['start_monotonic'] < cutoff for row in executions),
            'server_cutoff_present': server_cutoff['no_drain'] and snapshot['no_drain'],
            'no_late_credit': all(row['end_monotonic'] < cutoff for row in complete),
        })
        n = len(work['main'])
        domain_counts = collections.Counter(row['domain'] for row in main)
        math_counts = collections.Counter(row['source_domain'] for row in main if row['domain'] == 'mathematics')
        topology_counts = collections.Counter((row['domain'], tuple(row['stage_widths'])) for row in main)
        checks['four_public_domain_contract'] = all(
            row['kind'] in KINDS and row['domain'] in DOMAINS
            and row['kind'] == ('math' if row['domain'] == 'mathematics' else row['domain'])
            for row in main)
        checks['four_domain_equal_roots'] = domain_counts == {domain: n // 4 for domain in DOMAINS}
        checks['math_internal_half'] = math_counts == {'math': n // 8, 'mathqa': n // 8}
        checks['four_topologies_per_domain_balanced'] = _topology_balanced(topology_counts, n)
        checks['four_stage_graphs_preserved'] = all(
            len(row['stage_widths']) == 4 and tuple(row['stage_widths']) in TOPOLOGIES[row['domain']]
            and row['stage_widths'] == planned[row['collection_id']]['stage_widths']
            for row in main)
        strata = collections.Counter((row['domain'], row['collection_id'] % 4) for row in main)
        checks['domain_SLO_strata_differ_at_most_one'] = all(
            max(strata[(domain, slo)] for slo in range(4))
            - min(strata[(domain, slo)] for slo in range(4)) <= 1 for domain in DOMAINS)
    if runtime_method == 'Ours1':
        ours_checks, ours_metrics = _audit_ours1(case, output, runtime_receipt, main, requests, engine)
        checks.update(ours_checks)
    else:
        ours_metrics = {}
        checks['A_has_no_candidate_scheduler'] = runtime_method != 'A' or not runtime_receipt['candidate_scheduler_installed']

    resources = rows(output / 'WINDOW_GPU_CPU_SAMPLES.jsonl')
    checks['no_external_GPU_processes_observed'] = all(not row.get('external_gpu_processes') for row in resources)
    checks['resource_sampler_complete'] = read(output / 'RESOURCE_SAMPLER_DONE.json')['gate'] == 'PASS'
    coverage_end = max(row['end_monotonic'] for row in main) if reference else cutoff
    coverage = _coverage(resources, origin, coverage_end)
    checks['resource_window_coverage'] = coverage['gate'] == 'PASS'
    cache = read(output / 'MODEL_CACHE_READS.json')
    expected_cache = read(Path(protocol['study_controller_root']) / 'runtime_assets/CACHE_RECEIPT.json')
    shards = {name for name in expected_cache['files'] if name.endswith('.safetensors')}
    checks['verified_model_cache_reads'] = cache['gate'] == 'PASS' \
        and {row['canonical'] for row in cache['reads']} == shards \
        and all(row['sha256'] == expected_cache['files'][row['canonical']]['sha256'] for row in cache['reads'])
    predictor_cache = read(output / 'PREDICTOR_CACHE_READS.json')
    checks['identical_predictor_assets'] = predictor_cache['gate'] == 'PASS' and len(predictor_cache['reads']) == 2 \
        and all(row['sha256'] == expected_cache['files'][row['canonical']]['sha256'] for row in predictor_cache['reads'])

    timely = []
    credit = 0
    domain_credit = collections.Counter()
    for root in complete:
        within = root['end_monotonic'] - root['start_monotonic'] <= root['received_slo'][2] * len(root['stage_widths'])
        if not within:
            continue
        timely.append(root)
        value = 0
        for stage in root['stages']:
            for request in stage['requests']:
                native = engine[key(request)]
                value += native['prompt_tokens'] + 8 * native['output_tokens']
        credit += value
        domain_credit[root['domain']] += value
    token_rows = rows(output / 'WINDOW_TOKEN_DELTAS.jsonl')
    token_rows = [row for row in token_rows if row['phase'] == 'main' and origin <= row['monotonic'] < cutoff]
    output_tokens = sum(len(row['new_token_ids']) for row in token_rows)
    root_domains = {row['collection_id']: row['domain'] for row in main}
    domain_output = collections.Counter()
    for row in token_rows:
        domain_output[root_domains.get(row['collection_id'], 'unknown')] += len(row['new_token_ids'])
    cpu_rows = [row for row in rows(output / 'SCHEDULER_CPU_EVENTS.jsonl')
                if origin <= row['start_monotonic'] < cutoff]
    cpu_ms = [row['thread_cpu_ns'] / 1e6 for row in cpu_rows]
    metrics = {
        'measurement_denominator_seconds': horizon, 'arrived': len(main), 'completed': len(complete),
        'timely_completed': len(timely), 'credit': credit, 'credit_per_second': credit / horizon,
        'timely_roots_per_second': len(timely) / horizon,
        'window_output_tokens': output_tokens, 'output_tokens_per_second': output_tokens / horizon,
        'scheduler_cpu_P50_ms': percentile(cpu_ms, .5), 'scheduler_cpu_P95_ms': percentile(cpu_ms, .95),
        'scheduler_cpu_P99_ms': percentile(cpu_ms, .99),
        'scheduler_thread_cpu_seconds': sum(cpu_ms) / 1000,
        'resource_telemetry_coverage': coverage, 'experiment_method': method,
        'runtime_method': runtime_method,
        'mode': mode, 'workflow_mode': protocol['workflow_mode'],
        'all_public_benchmarks_zero_synthetic': True,
        **ours_metrics,
    }
    metrics['per_domain'] = {}
    for domain in DOMAINS:
        arrived = [row for row in main if row['domain'] == domain]
        done = [row for row in complete if row['domain'] == domain]
        good = [row for row in timely if row['domain'] == domain]
        metrics['per_domain'][domain] = {
            'arrived': len(arrived), 'completed': len(done), 'timely_completed': len(good),
            'credit': domain_credit[domain], 'credit_per_second': domain_credit[domain] / horizon,
            'timely_roots_per_second': len(good) / horizon,
            'output_tokens': domain_output[domain],
            'output_tokens_per_second': domain_output[domain] / horizon,
        }
    required = ['ASSET_PREFLIGHT.json', 'CONTROL_PORT_PREFLIGHT.json', 'CONTROL_PORT_STARTUP_SLOT.json',
                'GPU_IDLE_PREFLIGHT.json', 'GPU_IDLE_STARTUP_SLOT.json', 'GPU_IDLE_SERVER_LAUNCH.json',
                'ENGINE_READY.json', 'OWNED_PROCESSES.json', 'STARTUP_RESOURCE_SAMPLES.jsonl',
                'DYNAMIC_REQUESTS.jsonl', 'WORKFLOW_EVENTS.jsonl', 'TOOL_EVENTS.jsonl',
                'ROOT_RESULTS.json', 'WINDOW_TOKEN_DELTAS.jsonl', 'WINDOW_KV_SAMPLES.jsonl',
                'EXECUTOR_EVENTS.jsonl', 'SCHEDULER_CPU_EVENTS.jsonl', 'LIFETIME_TIMINGS.jsonl',
                'common_events.jsonl', 'engine_token_ids.jsonl', 'common_audit_summary.json',
                'COMPARISON_SUITE_RUNTIME.json', 'NATURAL_GENERATION_ADAPTER.json',
                'CONTROLLER_RECEIPT.json', 'RAW_PROCESS_RECEIPTS.json', 'TRANSPORT_DIAGNOSTICS.json',
                'TRANSPORT_SAMPLES.jsonl', 'WINDOW_GPU_CPU_SAMPLES.jsonl', 'RESOURCE_SAMPLER_DONE.json',
                'MODEL_CACHE_READS.json', 'PREDICTOR_CACHE_READS.json', 'CLIENT_DONE.json',
                'SHARED_PREDICTION_RUNTIME.json', 'EXECUTOR_OBSERVATION.json', 'SCHEDULER_CPU_RUNTIME.json']
    if not reference:
        required += ['CLIENT_CUTOFF_SNAPSHOT.json', 'WINDOW_SERVER_CUTOFF.json', 'WINDOW_OBSERVATION_RUNTIME.json']
    if work.get('warmup'):
        required += ['WARMUP_GATE.json']
    if runtime_method == 'Ours1':
        required += ['OURS1_DECISIONS.jsonl', 'OURS1_RUNTIME.json']
        ours_rt_path = output / 'OURS1_RUNTIME.json'
        ours_frozen_only = bool(ours_rt_path.is_file() and read(ours_rt_path).get('frozen_fit_only', False))
        if not ours_frozen_only:
            required += ['ONLINE_DONOR_EVENTS.jsonl', 'COLD_START_EVENTS.jsonl']
    checks['required_raw_traces_present'] = all((output / name).is_file() for name in required)
    raw = {str(path.relative_to(output)): {'sha256': sha(path), 'bytes': path.stat().st_size}
           for path in sorted(output.rglob('*')) if path.is_file()}
    result = {
        'gate': 'PASS' if all(checks.values()) else 'FAIL', 'case': str(case),
        'attempt': output.name, 'mode': mode, 'checks': checks, 'violations': bad,
        'metrics': metrics, 'raw': raw, 'runtime_method': runtime_method,
        'public_method': method,
        'credit_definition': 'sum over timely complete roots of actual native input tokens + 8*actual native output tokens, divided by H',
        'performance_gate_separate_from_technical_audit': True,
        'reference_metrics_diagnostic_only': reference,
        'replay_quality_is_not_online_chain_quality': replay,
    }
    dump(case / 'AUDIT.json', result)
    if result['gate'] != 'PASS' and raise_on_fail:
        raise RuntimeError('Technical audit failed: ' + str(case) + ' ' +
                           str([name for name, value in checks.items() if not value]))
    return result


def audit_reference(case):
    return audit(case, expected_mode='reference_generation')


def audit_formal(case):
    return audit(case, expected_mode='formal')


def verify_audit(case):
    case = Path(case)
    result = read(case / 'AUDIT.json')
    if result.get('gate') != 'PASS' or not all(result['checks'].values()):
        return False
    output = case / 'attempts' / result['attempt']
    current = {str(path.relative_to(output)) for path in output.rglob('*') if path.is_file()}
    if current != set(result['raw']):
        return False
    try:
        if any(sha(output / name) != row['sha256'] or (output / name).stat().st_size != row['bytes']
               for name, row in result['raw'].items()):
            return False
        from process_identity import same
        controller = read(output / 'CONTROLLER_RECEIPT.json')
        if any(same(row) for row in controller['processes']):
            return False
        spec = read(case / 'CASE_SPEC.json')
        suite = read(case / 'SUITE_SPEC.json')
        if any(sha(case / 'candidate_source' / name) != digest
               for name, digest in suite.get('candidate_hashes', {}).items()):
            return False
        return sha(case / 'PROTOCOL.json') == spec['protocol_sha256'] \
            and sha(case / 'WORKLOAD.json') == spec['workload_sha256']
    except (FileNotFoundError, KeyError):
        return False


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1]), indent=2))
