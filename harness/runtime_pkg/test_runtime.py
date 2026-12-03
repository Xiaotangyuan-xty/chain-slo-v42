"""Pure-CPU contract tests for stage97 (Anew vs ours_fixed paired study)."""
import collections
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from prepare_remote import (DOMAINS, FOUR_TOPOS, KINDS, MODEL_PATH, PAIR_GROUPS,
                            TOPOLOGIES, UUIDS, dump, make_case, read, sha, source_hashes)
from mixture import canonical_hash, make_work, paired_workloads
from replay_client import build_payload
from controller import gpu_idle, server_arguments
from analyze import _pair, analyze, evaluate_performance_gate
from install_suite_runtime import verify_candidate_sources
from archive import archive
from audit import _topology_balanced, audit
from plan import plan_formal
from driver import _finish
from gpu2_platform import adapt_tree

RUNTIME = Path(__file__).resolve().parent


def tasks(prefix='formal', topologies=None):
    result = []
    topos = topologies or FOUR_TOPOS
    for kind in KINDS:
        domain = 'mathematics' if kind == 'math' else kind
        sources = ('math', 'mathqa') if kind == 'math' else (domain,)
        for source in sources:
            for ti, topology in enumerate(topos):
                result.append({'id': prefix + '_' + kind + '_' + source + '_' + str(ti),
                               'kind': kind, 'domain': domain, 'source_domain': source,
                               'stage_widths': list(topology), 'input': {'prompt': 'public'}})
    return result


def profile():
    return {'model_path': MODEL_PATH, 'qrf_model': '/qrf/model.pkl',
            'qrf_vectorizer': '/qrf/vectorizer.pkl',
            'resources': {}, 'expected_resource_caps': {}}


def analysis_record(method, group_spec, **changes):
    record = {'case': '/fixture/g' + str(group_spec['group']) + '_' + method,
              'method': method, 'runtime_method': method, 'part': 'main',
              'pair_group': group_spec['group'], 'pair_name': group_spec['name'],
              'rate': group_spec['rate'], 'GPU': group_spec['gpu'],
              'gpu_uuid': UUIDS[group_spec['gpu']],
              'B_blocks': 12495, 'default_B': 12495,
              'N': group_spec['N'], 'H': group_spec['H'], 'seed': group_spec['seed'],
              'workload_sha256': 'workload-g' + str(group_spec['group']),
              'audit_gate': 'PASS', 'raw_verified': True,
              'credit_per_second': 20. if method == 'Ours1' else 10.,
              'timely_completed': 120 if method == 'Ours1' else 80,
              'timely_roots_per_second': 0.06, 'output_tokens_per_second': 30.,
              'scheduler_thread_cpu_seconds': 4.}
    record.update(changes)
    return record


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.public = tasks()
        self.warmup = tasks('independent_warmup')

    def test_gpu_whitelist_and_strict_idle(self):
        self.assertEqual(set(UUIDS), {0, 1})
        self.assertEqual(UUIDS[0], 'GPU-ff8c7d5c-f75c-26e1-43de-b40ca283f938')
        self.assertEqual(UUIDS[1], 'GPU-f5874940-7f3b-ad3e-b810-bc7dda423d1a')
        state = {'physical_gpu_index': 0, 'gpu_uuid': UUIDS[0], 'memory_used_MiB': 0,
                 'utilization_gpu_percent': 0, 'process_rows': []}
        self.assertTrue(gpu_idle(state, 0))
        for change in ({'memory_used_MiB': 1}, {'utilization_gpu_percent': 1},
                       {'process_rows': [{'pid': 10}]}, {'gpu_uuid': UUIDS[1]},
                       {'physical_gpu_index': 1}):
            self.assertFalse(gpu_idle({**state, **change}, 0))
        with self.assertRaises(KeyError):
            gpu_idle(state, 2)

    def test_paired_workloads_and_topology_balance_for_dual_rates(self):
        for group_spec in PAIR_GROUPS:
            expected_n = group_spec['N']
            first, second = paired_workloads(
                self.public, self.warmup, rate=group_spec['rate'],
                seed=group_spec['seed'], H=group_spec['H'], N=expected_n)
            self.assertEqual(len(first['main']), expected_n)
            self.assertEqual(first['N'], expected_n)
            self.assertEqual(first['rate'], group_spec['rate'])
            self.assertEqual(first['H'], 1800.0)
            self.assertEqual(first['seed'], group_spec['seed'])
            self.assertEqual(canonical_hash(first), canonical_hash(second))

            counts = collections.Counter(row['domain'] for row in first['main'])
            self.assertEqual(counts, {domain: expected_n // 4 for domain in DOMAINS})
            math_counts = collections.Counter(row['source_domain'] for row in first['main']
                                              if row['domain'] == 'mathematics')
            self.assertEqual(math_counts, {'math': expected_n // 8, 'mathqa': expected_n // 8})
            topos = collections.Counter((row['domain'], tuple(row['stage_widths']))
                                        for row in first['main'])
            self.assertTrue(_topology_balanced(topos, expected_n))
            per_dom = expected_n // 4
            q, rem = divmod(per_dom, 4)
            expected_vals = sorted([q + (1 if i < rem else 0) for i in range(4)])
            for domain in DOMAINS:
                vals = sorted(topos[(domain, top)] for top in TOPOLOGIES[domain])
                self.assertEqual(vals, expected_vals)
            for row in first['main']:
                multiplier = row['collection_id'] % 4 + 1
                self.assertEqual(row['received_slo'], [2. * multiplier, .1 * multiplier, 20. * multiplier])
            self.assertEqual(len(first['warmup']), 8)
            self.assertTrue({row['task_id'] for row in first['warmup']}.isdisjoint(
                row['task_id'] for row in first['main']))

    def test_payload_online_flag_and_replay_target(self):
        task = self.public[0]
        base = {'collection_id': 7, 'stage_id': 1, 'request_id': 0,
                'received_slo': [2., .1, 20.], 'stop_token_ids': [128001]}
        common = dict(prompt='prompt', input_len=3, cap=8, widths=[2, 2, 1, 1], start=1.)
        warmup = build_payload(task, base, 'warmup', **common)
        main = build_payload(task, base, 'main', target=5, **common)
        self.assertFalse(warmup['chain_online_learning'])
        self.assertFalse(warmup['request_info']['chain_online_learning'])
        self.assertTrue(main['chain_online_learning'])
        self.assertTrue(main['request_info']['chain_online_learning'])
        self.assertEqual(main['chain_task_id'], task['id'])
        self.assertNotIn('target_output_length', warmup['sampling_params'])
        self.assertEqual(main['sampling_params']['target_output_length'], 5)

    def _study(self, directory):
        study = Path(directory)
        for folder in ('programs', 'common_runtime', 'runtime_repo'):
            (study / 'snapshot' / folder).mkdir(parents=True)
        for name in ('prediction_transport.py', 'native_tot_adapter.py',
                     'execution_observation.py', 'shared_prediction.py'):
            (study / 'snapshot/common_runtime' / name).write_text('# fixture\n')
        (study / 'snapshot/programs/lifetime_observation.py').write_text('# fixture\n')
        for split, values in (('formal', self.public), ('warmup', self.warmup)):
            for kind in KINDS:
                selected = [task for task in values if task['kind'] == kind]
                dump(study / 'data/replay/data/prepared' / (kind + '_' + split + '.json'), selected)
                dump(study / 'data/replay/data/prepared' / (kind + '_' + split + '_answers.json'), {})
        for name in ('__init__.py', 'install.py', 'native_chain.py', 'chain_forecast.py', 'chain_admission.py'):
            (study / 'candidate_source/programs/ours1' / name).parent.mkdir(parents=True, exist_ok=True)
            (study / 'candidate_source/programs/ours1' / name).write_text('# candidate ' + name + '\n')
        dump(study / 'assets/OURS1_FIT_MODEL.json', {'records': [], 'fit_sha256': 'fixture'})
        return study

    def test_make_case_and_anew_server_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            study = self._study(directory)
            capacity = make_case('capacity0', 0, 'native_vllm', 'capacity',
                                 {'main': [], 'warmup': []}, study_root=study,
                                 model_profile=profile(), generation_stop_token_ids=[128001],
                                 natural_stop_backend_sha256='a' * 64)
            p = read(capacity / 'PROTOCOL.json')
            self.assertIsNone(p['resources']['num_gpu_blocks_override'])
            args = server_arguments(p, read(capacity / 'MODEL_PROFILE.json'), 'python', capacity, 'out')
            self.assertNotIn('--num-gpu-blocks-override', args)
            self.assertIn('--disable-prediction', args)
            self.assertIn('--disable-graph-matching', args)
            self.assertIn('--gmax-window', args)
            self.assertIn('--refine-interval', args)
            self.assertIn('--refine-mode', args)

            work = make_work(self.public, rate=.2, seed=2026120102, H=1800, N=360, warmup_public=self.warmup)
            for index, method in enumerate(('A', 'Ours1')):
                case = make_case('case_' + method, 0, method, 'formal', work,
                                 default_B=12495, rate=.2, part='main', dataset='replay',
                                 index=index, study_root=study, model_profile=profile(),
                                 generation_stop_token_ids=[128001], natural_stop_backend_sha256='a' * 64)
                cp = read(case / 'PROTOCOL.json')
                self.assertEqual(cp['cutoff_seconds'], 1800.0)
                self.assertTrue(cp['no_drain'])
                self.assertEqual(read(case / 'MODEL_PROFILE.json')['repo'],
                                 '/mnt/sda1/xuetianyou-a40/agent-dispatch-experiments/idea1_continuity/'
                                 'idea3_full_jitserve_compare_20261027T121314Z_v1/jitserve_official_anew')
                sargs = server_arguments(cp, read(case / 'MODEL_PROFILE.json'), 'python', case, 'out')
                self.assertIn('--num-gpu-blocks-override', sargs)
                self.assertIn('12495', sargs)
                if method == 'Ours1':
                    verify_candidate_sources(case)
                    self.assertTrue((case / 'candidate_source/assets/OURS1_FIT_MODEL.json').is_file())

    def test_plan_formal_dual_gpu_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            study = self._study(directory)
            # Expand formal tasks to 128 per class so plan_formal passes strict count checks
            for kind in KINDS:
                domain = 'mathematics' if kind == 'math' else kind
                sources = ('math', 'mathqa') if kind == 'math' else (domain,)
                rows = []
                for idx in range(128):
                    src = sources[idx % len(sources)]
                    top = FOUR_TOPOS[(idx // len(sources)) % 4]
                    rows.append({'id': f'f_{kind}_{idx}', 'kind': kind, 'domain': domain,
                                 'source_domain': src, 'stage_widths': list(top), 'input': {'prompt': 'p'}})
                dump(study / 'data/replay/data/prepared' / (kind + '_formal.json'), rows)
            for gpu in (0, 1):
                dump(study / 'capacity' / f'gpu{gpu}' / 'CAPACITY.json',
                     {'gate': 'PASS', 'B_blocks': 12495, 'requests_sent': 0, 'native_vllm': True})
            dump(study / 'REPLAY_FREEZE.json', {'gate': 'PASS'})
            with patch('prepare_remote.ANEW_REPO', study), \
                 patch('prepare_remote.MODEL_PATH', MODEL_PATH), \
                 patch('prepare_remote._stop_tokens', return_value=[128001, 128008, 128009]):
                # Write minimal stop_checker/slo_tracker and MODEL_PROFILE for make_case
                dump(study / 'runtime_assets/MODEL_PROFILE.json', profile())
                (study / 'third_party/vllm/vllm/engine/output_processor').mkdir(parents=True)
                (study / 'third_party/vllm/vllm/engine/output_processor/stop_checker.py').write_text('# sc\n')
                (study / 'jitserve/slo_tracker').mkdir(parents=True)
                (study / 'jitserve/slo_tracker/slo_tracker.py').write_text('# st\n')
                # Adjust CASE_SPEC check inside plan_formal via real call
                with patch('prepare_remote.read', side_effect=read):
                    qpath = plan_formal(study)
                    from plan import plan_ablation
                    apath = plan_ablation(study)
            q = read(qpath)
            self.assertEqual(len(q['0']), 4)
            self.assertEqual(len(q['1']), 4)
            self.assertEqual([r['experiment_method'] for r in q['0']], ['A', 'Ours1', 'A', 'Ours1'])
            self.assertEqual([r['experiment_method'] for r in q['1']], ['A', 'Ours1', 'A', 'Ours1'])
            self.assertEqual(q['0'][0]['workload_sha256'], q['0'][1]['workload_sha256'])
            self.assertEqual(q['0'][2]['workload_sha256'], q['0'][3]['workload_sha256'])
            self.assertEqual(q['1'][0]['workload_sha256'], q['1'][1]['workload_sha256'])
            self.assertEqual(q['1'][2]['workload_sha256'], q['1'][3]['workload_sha256'])
            aq = read(apath)
            from plan import ABLATION_SPECS
            self.assertEqual(len(aq['0']), sum(1 for item in ABLATION_SPECS if item['gpu'] == 0))
            self.assertEqual(len(aq['1']), sum(1 for item in ABLATION_SPECS if item['gpu'] == 1))

    def test_analyze_dual_gpu_pairing(self):
        main = []
        for g in PAIR_GROUPS:
            main.append(analysis_record('A', g, credit_per_second=12.0))
            main.append(analysis_record('Ours1', g, credit_per_second=16.5))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('analyze.collect', return_value={'main': main}):
                res = analyze(root)
            self.assertEqual(res['technical_gate'], 'PASS')
            self.assertEqual(res['performance_gate'], 'PASS')
            self.assertAlmostEqual(res['summary']['mean_A_credit_per_second'], 12.0)
            self.assertAlmostEqual(res['summary']['mean_Ours1_credit_per_second'], 16.5)
            self.assertEqual(len(res['pairs']), len(PAIR_GROUPS))
            self.assertTrue(all(p['same_cell'] for p in res['pairs']))
            # Verify evaluate_performance_gate fails cleanly if one group regresses
            bad_pairs = copy.deepcopy(res['pairs'])
            bad_pairs[1]['Ours1_credit_per_second'] = 10.0
            self.assertFalse(evaluate_performance_gate(bad_pairs))

    def test_prediction_transport_and_shared_prediction_conditional_refine(self):
        from types import SimpleNamespace
        from prediction_transport import PROTOCOL, handle
        from shared_prediction import install as install_shared

        # Test prediction_transport.handle with -1 sparse tail and conditional decoded len
        import socket
        s1, s2 = socket.socketpair()
        try:
            def run_srv():
                with s2:
                    handle(s2, lambda prompts, decoded=None: [-1] if decoded == [100] else [220])
            import threading
            t = threading.Thread(target=run_srv)
            t.start()
            from prediction_transport import send_frame, recv_frame
            send_frame(s1, {'protocol': PROTOCOL, 'id': 'x1', 'prompt': ['hello'], 'decoded': [100]})
            reply = recv_frame(s1)
            self.assertEqual(reply['output_len'], [-1])
            s1.close()
            t.join(timeout=5)
        finally:
            try:
                s1.close()
            except Exception:
                pass

        # Test shared_prediction update with conditional refinement & negative sentinel
        class DummyPolicy:
            def __init__(self):
                self.seq_group_dict = {1: []}
                self.seq_group_slo_dict = {}
            def allocation_control(self, sg):
                return sg.predict_output_length
            def get_priority(self, sg):
                return (-1.0, 1.0)
            def delete_seq_group(self, sg):
                pass

        srv = SimpleNamespace(refine_mode='conditional', refine_interval=50)
        install_shared(srv, DummyPolicy, method='A', port=25001, predictor_protocol=PROTOCOL)
        info = SimpleNamespace(collection_id=1, stage_id=0, request_id='r0', output_len=1024, prediction_revision=0)
        srv._length_oracle_predictor = lambda i: 200
        srv.predict_and_update_request_info(info, 'p', decoded_len=0)
        self.assertEqual(info.output_len, 200)
        self.assertEqual(info.prediction_revision, 1)
        srv._length_oracle_predictor = lambda i: -1
        srv.predict_and_update_request_info(info, 'p', decoded_len=190)
        self.assertEqual(info.output_len, 240)
        self.assertEqual(info.prediction_revision, 2)

        class ReadOnlySeqGroup:
            def __init__(self, rinfo):
                self.collection_id = 1
                self.request_id = 'r0'
                self.request_info = rinfo
            @property
            def predict_output_length(self):
                return self.request_info.output_len

        pol = DummyPolicy()
        sg = ReadOnlySeqGroup(info)
        pol.seq_group_dict = {1: [sg]}
        pol.seq_group_slo_dict = {'r0': (-9.0, 1.0)}
        self.assertEqual(pol.allocation_control(sg), 240)
        self.assertEqual(pol.get_priority(sg), (-1.0, 1.0))
        self.assertNotIn('r0', pol.seq_group_slo_dict)

    def test_adapt_tree_and_archive(self):
        sample = 'def device_id_to_physical_device_id(device_id):\n    return device_id\ndef warn_if_different_devices():\n    print("warn")\n'
        tree, changed = adapt_tree(sample, 1, UUIDS[1])
        self.assertEqual(sorted(changed), ['device_id_to_physical_device_id', 'warn_if_different_devices'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            f = root / 'config/case.json'
            f.parent.mkdir(parents=True)
            f.write_text('{"x": 1}\n')
            receipt = archive(root)
            self.assertEqual(receipt['gate'], 'PASS')
            self.assertEqual(receipt['members']['config/case.json']['sha256'], sha(f))

    def test_ours1_clean_frozen_fit_d2_and_throttled_d3(self):
        import sys as _sys
        roots = [
            Path(__file__).resolve().parent / 'candidate_source/programs',
            Path(__file__).resolve().parents[2] / 'programs',
        ]
        prog_root = next((p for p in roots if (p / 'ours1/chain_admission.py').is_file()), None)
        self.assertIsNotNone(prog_root, 'ours1 candidate source must be present for unit tests')
        if str(prog_root) not in _sys.path:
            _sys.path.insert(0, str(prog_root))
        from ours1.chain_forecast import StageForecaster
        from ours1.chain_admission import select as admit_select

        records = [
            {'id': f'd{i}', 'domain': 'bbh', 'stages': [
                {'inputs': [250], 'outputs': [120 + i * 25]},
                {'inputs': [450], 'outputs': [80 + i * 20]},
                {'inputs': [600], 'outputs': [60 + i * 15]},
                {'inputs': [700], 'outputs': [40 + i * 10]},
            ]} for i in range(10)
        ]
        forecaster = StageForecaster({'records': records})
        # 1. Pure frozen FIT: no online donor window or cold-start probing attributes
        self.assertFalse(hasattr(forecaster, 'insert_completed'))
        self.assertFalse(hasattr(forecaster, 'online'))

        meta = {
            'chain_domain': 'bbh', 'stages': 4, 'widths': [1, 1, 1, 1],
            'observed': {}, 'neighbor_cache': {}, 'future_max_tokens': 512,
        }
        views = [{'request': 'r0', 'member': 0, 'declared_input': 250,
                  'prompt': 250, 'generated': 10, 'max_tokens': 512,
                  'prefill_tokens': 0, 'arrival': 0.0}]

        # 2. Expired chain strictly flagged and short-circuited
        exp_est = forecaster.estimate(meta, 0, views, slack=-0.5, token_seconds=0.04)
        self.assertTrue(exp_est['expired'])
        self.assertEqual(exp_est['probability'], 0.0)

        # 3. Unseen topology automatically uses domain-level FIT fallback (no cold probes)
        meta_unseen = {**meta, 'widths': [1, 3, 1, 1], 'neighbor_cache': {}}
        masked = forecaster.fork(masked_widths=[[1, 3, 1, 1]])
        donors = masked.neighbors(meta_unseen, 0, views)
        self.assertEqual(len(donors), 10)
        self.assertEqual(masked.stats['domain_fallback_retrievals'], 1)
        unseen_est = masked.estimate(meta_unseen, 0, views, slack=80.0, token_seconds=0.04)
        self.assertTrue(unseen_est['supported'])
        self.assertGreater(unseen_est['probability'], 0.0)

        # 4. Static waiting cache hits across repeated calls without online_version thrash
        wait_views = [{**views[0], 'generated': 0}]
        forecaster.estimate(meta, 0, wait_views, slack=60.0, token_seconds=0.04)
        forecaster.estimate(meta, 0, wait_views, slack=55.0, token_seconds=0.04)
        self.assertEqual(forecaster.stats['static_eval_hits'], 1)

        # 5. D2 admission: positive-only ranking + bounded hard residency protection P_t
        def mk_goal(cid, prob, score, slack, cmin, ddl, arr, n_mem=1, prompt=256, expired=False):
            return {
                'chain': cid, 'stage': 0, 'deadline': ddl, 'arrival': arr,
                'probability': prob, 'score': score, 'slack_seconds': slack,
                'critical_min_seconds': cmin,
                'critical_mean_seconds': (None if cmin is None else cmin + 2.0),
                'expired': expired,
                'members': [{'request': f'req_{cid}_{k}', 'arrival': arr + k * 0.01,
                             'prompt': prompt, 'generated': 16, 'max_tokens': 512}
                            for k in range(n_mem)],
            }

        goals = [
            mk_goal(1, prob=1.0, score=20.0, slack=100.0, cmin=30.0, ddl=100.0, arr=1.0),
            mk_goal(2, prob=0.0, score=0.0, slack=50.0, cmin=55.0, ddl=50.0, arr=2.0),
            mk_goal(3, prob=0.0, score=0.0, slack=-1.0, cmin=5.0, ddl=-1.0, arr=0.5, expired=True),
        ]
        sel_clean, _ = admit_select(goals, capacity=1000, max_seqs=10)
        self.assertEqual(sel_clean, {'req_1_0'})

        # Hard residency protection P_t keeps req_2_0 inside working set
        sel_pt, rows_pt = admit_select(goals, capacity=1000, max_seqs=10, protected_requests={'req_2_0'})
        self.assertEqual(sel_pt, {'req_1_0', 'req_2_0'})
        by_cid = {r['chain']: r for r in rows_pt}
        self.assertEqual(by_cid[2]['admit_tier'], 'protected')

        # 6. Short-horizon KV charging and sibling Cohort admission
        kv_goals = [
            mk_goal(10, prob=1.0, score=30.0, slack=100.0, cmin=20.0, ddl=100.0, arr=1.0, n_mem=2, prompt=1600),
            mk_goal(11, prob=1.0, score=10.0, slack=100.0, cmin=20.0, ddl=100.0, arr=2.0, n_mem=1, prompt=256),
        ]
        sel_kv, _ = admit_select(kv_goals, capacity=150, max_seqs=3, use_kv_budget=True, use_cohort=True)
        self.assertEqual(sel_kv, {'req_10_0', 'req_11_0'})
        sel_nokv, _ = admit_select(kv_goals, capacity=150, max_seqs=3, use_kv_budget=False, use_cohort=True)
        self.assertEqual(sel_nokv, {'req_10_0', 'req_10_1', 'req_11_0'})

        coh_goals = [
            mk_goal(20, prob=1.0, score=50.0, slack=100.0, cmin=20.0, ddl=100.0, arr=1.0, n_mem=1),
            mk_goal(21, prob=1.0, score=30.0, slack=100.0, cmin=20.0, ddl=100.0, arr=2.0, n_mem=2),
            mk_goal(22, prob=1.0, score=10.0, slack=100.0, cmin=20.0, ddl=100.0, arr=3.0, n_mem=1),
        ]
        sel_coh, _ = admit_select(coh_goals, capacity=1000, max_seqs=2, use_cohort=True)
        self.assertEqual(sel_coh, {'req_20_0', 'req_22_0'})
        sel_nocoh, _ = admit_select(coh_goals, capacity=1000, max_seqs=2, use_cohort=False)
        self.assertEqual(sel_nocoh, {'req_20_0', 'req_21_0'})

        # 7. Fix #1: Survivor boundary test (0, 1, 2, 3 survivors) — never inflate prob
        #    when only 1 or 2 donors survive.
        surv_records = [
            {'id': f's{i}', 'domain': 'bbh', 'stages': [
                {'inputs': [100], 'outputs': [out_len]},
                {'inputs': [100], 'outputs': [100]},
            ]}
            for i, out_len in enumerate([100, 100, 100, 400, 450, 500])
        ]
        sf = StageForecaster({'records': surv_records})
        s_meta = {
            'chain_domain': 'bbh', 'stages': 2, 'widths': [1, 1],
            'observed': {}, 'neighbor_cache': {}, 'future_max_tokens': 1024,
        }
        # Slack = 7.0s at token_seconds = 0.04s:
        # Dead donors with remaining=0 would give 6.37s <= 7.0s (false positive!),
        # whereas 0-survivor floor (25 tok) gives 7.45s > 7.0s and 1/2/3 survivors
        # give >= 8.10s > 7.0s -> prob MUST stay 0.0 for all 3/2/1/0 survivors!
        for gen, exp_donors, exp_backoff in (
            (200, 3, False),   # 3 survivors: 400, 450, 500
            (410, 2, False),   # 2 survivors: 450, 500 (previously polluted by 4 dead donors!)
            (460, 1, False),   # 1 survivor: 500 (previously polluted by 5 dead donors!)
            (550, 6, True),    # 0 survivors: backoff with 25-token residual floor
        ):
            v = [{'request': 'rs', 'member': 0, 'declared_input': 100,
                  'prompt': 100, 'generated': gen, 'max_tokens': 1024,
                  'prefill_tokens': 0, 'arrival': 0.0}]
            est = sf.estimate(s_meta, 0, v, slack=7.0, token_seconds=0.04)
            self.assertEqual(est['donors'], exp_donors)
            self.assertEqual(est['survival_backoff'], exp_backoff)
            self.assertEqual(est['probability'], 0.0)
            self.assertGreater(est['critical_min_seconds'], 7.0)

        # 8. Fix #5: Distinguish no_fit_donor (None fallback) vs all-FIT-supported prob=0
        #    (bounded single-chain best-effort, never bypass working-set filter).
        all_zero_supported = [
            {**mk_goal(30, prob=0.0, score=0.0, slack=10.0, cmin=12.0, ddl=10.0, arr=1.0), 'supported': True},
            {**mk_goal(31, prob=0.0, score=0.0, slack=10.0, cmin=30.0, ddl=11.0, arr=2.0), 'supported': True},
            {**mk_goal(32, prob=0.0, score=0.0, slack=-2.0, cmin=None, ddl=-2.0, arr=0.5, expired=True), 'supported': True},
        ]
        sel_be, rows_be = admit_select(all_zero_supported, capacity=1000, max_seqs=10)
        self.assertIsNotNone(sel_be)
        self.assertEqual(sel_be, {'req_30_0'})
        by_be = {r['chain']: r for r in rows_be}
        self.assertEqual(by_be[30]['admit_tier'], 'best_effort_single')
        self.assertEqual(by_be[31]['admit_tier'], 'rejected')
        self.assertEqual(by_be[32]['admit_tier'], 'rejected')

        # All FIT-supported & all expired -> empty set, never None
        all_expired = [
            {**mk_goal(33, prob=0.0, score=0.0, slack=-1.0, cmin=None, ddl=-1.0, arr=0.5, expired=True), 'supported': True},
        ]
        sel_exp, _ = admit_select(all_expired, capacity=1000, max_seqs=10)
        self.assertEqual(sel_exp, set())

        # Genuine no_fit_donor (supported=False) -> None native fallback
        unsupported = [
            {**mk_goal(34, prob=0.0, score=0.0, slack=50.0, cmin=None, ddl=50.0, arr=1.0), 'supported': False},
        ]
        sel_unsup, _ = admit_select(unsupported, capacity=1000, max_seqs=10)
        self.assertIsNone(sel_unsup)

        # 9. Fix #4: plan.ABLATION_SPECS must contain ONLY valid active keys (no obsolete keys)
        from plan import ABLATION_SPECS
        valid_keys = {
            'variant', 'enable_underfull_arrival_replan',
            'underfull_arrival_cooldown_ticks', 'underfull_arrival_include_successors',
            'enable_periodic_replan', 'periodic_replan_ticks', 'enable_empty_replan',
            'enable_workset_filter', 'enable_kv_budget', 'enable_cohort_admission',
            'enable_residency_protection', 'protection_tokens', 'enable_swap_leak_fix',
            'enable_fast_track_continuation', 'enable_standby_refill',
            'standby_min_score_ratio', 'incumbent_density_factor',
            'continued_incumbent_factor',
            'include_future_work', 'include_future_critical',
            'masked_widths',
        }
        for spec in ABLATION_SPECS:
            unknown = set(spec['config']) - valid_keys
            self.assertEqual(unknown, set(), f'Stale config keys in {spec["name"]}: {unknown}')


if __name__ == '__main__':
    unittest.main()
