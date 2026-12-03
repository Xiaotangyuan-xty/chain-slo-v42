"""Clean whole-workflow scheduler: frozen FIT D1 + P_t/KV/Cohort D2 + throttled D3."""
from collections import Counter, deque
import heapq
from pathlib import Path
import statistics
import time

from vllm.core.scheduler import PreemptionMode, SchedulerOutputs
from vllm.sequence import SequenceStatus
try:
    from vllm.core.block.cpu_gpu_block_allocator import NullBlock
except Exception:  # pragma: no cover - optional in lightweight test stubs
    NullBlock = ()
from jitserve.scheduler.policy import SLOPolicy
from jitserve.scheduler.slo_scheduler import SLOScheduler
from .chain_forecast import StageForecaster
from .chain_admission import select, blocks


MODEL_PATH = Path(__file__).resolve().parents[2] / 'assets/OURS1_FIT_MODEL.json'
MODEL = StageForecaster.load(MODEL_PATH, missing_ok=True)

DEFAULT_CONFIG = {
    'variant': 'ours1_clean',
    'enable_underfull_arrival_replan': True,
    'underfull_arrival_cooldown_ticks': 15,
    'underfull_arrival_include_successors': True,
    'enable_periodic_replan': False,
    'periodic_replan_ticks': 50,
    'enable_empty_replan': True,
    'enable_workset_filter': True,
    'enable_kv_budget': True,
    'enable_cohort_admission': True,
    'enable_residency_protection': False,
    'protection_tokens': 32,
    'enable_swap_leak_fix': True,
    'enable_fast_track_continuation': True,
    'enable_standby_refill': True,
    'standby_min_score_ratio': 0.85,
    'incumbent_density_factor': 1.50,
    'continued_incumbent_factor': 2.00,
    'include_future_work': True,
    'include_future_critical': True,
    'masked_widths': [],
}


def merge_config(base, overrides):
    cfg = dict(base)
    if overrides is None:
        return cfg
    if not isinstance(overrides, dict):
        raise TypeError('Ours1 config overrides must be a dict')
    unknown = sorted(set(overrides) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError('Unknown or obsolete Ours1 config keys: ' +
                         ', '.join(unknown))
    cfg.update(overrides)
    return cfg


class ChainCompletionPolicy(SLOPolicy):
    version = 'Ours1'

    def __init__(self, model=None):
        super().__init__(schedule_interval=50, penalty_factor=100)
        self.model = model if model is not None else MODEL.fork()
        self.chains = {}
        self.priorities = {}
        self.draining = True
        self.deadline_heap = []
        self.membership_epoch = 0

    def add_seq_group(self, seq_group):
        info = seq_group.request_info
        cid = seq_group.collection_id
        previous = self.chains.get(cid)
        fresh = previous is None or (info.stage_id == 0 and
                                     (previous['finished'] or previous['aborted']))
        if fresh:
            prior_version = previous.get('deadline_version', 0) if previous else 0
            stages = getattr(info, 'chain_stage_count', 6)
            self.chains[cid] = {
                'stages': stages,
                'widths': list(getattr(info, 'chain_stage_widths',
                                       [1] * stages)),
                'chain_domain': getattr(info, 'chain_domain', None),
                'chain_task_id': getattr(info, 'chain_task_id', None),
                'collection_id': cid,
                'deadline': info.chain_deadline,
                'observed': {}, 'neighbor_cache': {},
                'finished': False, 'aborted': False,
                'deadline_version': prior_version,
            }
        meta = self.chains[cid]
        meta['last_stage'] = info.stage_id
        meta['future_max_tokens'] = getattr(
            info, 'chain_future_max_tokens',
            meta.get('future_max_tokens', 1024))
        deadline = min(meta['deadline'], info.chain_deadline)
        if fresh or deadline != meta['deadline']:
            meta['deadline'] = deadline
            meta['deadline_version'] += 1
            heapq.heappush(self.deadline_heap,
                           (-deadline, cid, meta['deadline_version']))
        self.membership_epoch += 1
        if len(self.deadline_heap) > 4 * len(self.chains) + 64:
            self.deadline_heap = [
                (-item['deadline'], chain, item['deadline_version'])
                for chain, item in self.chains.items()
                if not item['finished'] and not item['aborted']]
            heapq.heapify(self.deadline_heap)
        super().add_seq_group(seq_group)

    def has_live_credit(self, now):
        while self.deadline_heap:
            negative, cid, version = self.deadline_heap[0]
            meta = self.chains.get(cid)
            if (meta is None or meta['finished'] or meta['aborted'] or
                    version != meta['deadline_version']):
                heapq.heappop(self.deadline_heap)
                continue
            return -negative > now
        return False

    def _remove_group(self, seq_group):
        groups = self.seq_group_dict.get(seq_group.collection_id)
        if groups is not None:
            if seq_group in groups:
                groups.remove(seq_group)
            if not groups:
                self.seq_group_dict.pop(seq_group.collection_id, None)

    def mark_aborted(self, seq_group, technical=False):
        meta = self.chains.get(seq_group.collection_id)
        if meta is None:
            return
        if not meta['aborted']:
            meta['aborted'] = True
            meta['stage_done_monotonic'] = None
            meta['deadline_version'] += 1
            meta['neighbor_cache'].clear()
        self.membership_epoch += 1
        self.priorities.pop(seq_group.request_id, None)
        self._remove_group(seq_group)

    def delete_seq_group(self, seq_group):
        info = seq_group.request_info
        meta = self.chains.get(seq_group.collection_id)
        if meta is None:
            super().delete_seq_group(seq_group)
            return
        status = seq_group.first_seq.status
        if status == SequenceStatus.FINISHED_ABORTED:
            self.mark_aborted(seq_group)
        elif status == SequenceStatus.FINISHED_IGNORED:
            self.mark_aborted(seq_group, technical=True)
        elif not meta['aborted']:
            stage = meta['observed'].setdefault(info.stage_id, {})
            seq = seq_group.first_seq
            stage[info.request_id] = {
                'declared_input': info.input_len,
                'output': seq.get_output_len(),
            }
            final_stage = info.stage_id == meta['stages'] - 1
            if (final_stage and not meta['finished'] and
                    len(stage) >= meta['widths'][info.stage_id]):
                meta['finished'] = True
                meta['stage_done_monotonic'] = None
                meta['neighbor_cache'].clear()
            elif (not final_stage and
                  len(stage) >= meta['widths'][info.stage_id]):
                meta['stage_done_monotonic'] = time.perf_counter()
                meta['next_stage_id'] = info.stage_id + 1
        self.membership_epoch += 1
        self.priorities.pop(seq_group.request_id, None)
        super().delete_seq_group(seq_group)

    def get_priority(self, group):
        if self.draining:
            return (2, group.arrival_time)
        return self.priorities.get(
            group.request_id,
            (1, group.request_info.chain_deadline, group.arrival_time))

    def goals(self, groups, now, token_seconds=None):
        grouped = {}
        for group in groups:
            grouped.setdefault(group.collection_id, []).append(group)
        result = []
        if token_seconds is None:
            seconds = max(.01, min(.2, self._get_interval_time()))
        else:
            seconds = max(.01, min(.2, float(token_seconds)))
        self.priorities = {}
        for cid, chain_groups in grouped.items():
            stage = chain_groups[0].request_info.stage_id
            if any(group.request_info.stage_id != stage
                   for group in chain_groups):
                raise RuntimeError('Concurrent stages in one chain')
            meta = self.chains[cid]
            views = [{
                'request': group.request_id,
                'member': group.request_info.request_id,
                'declared_input': group.request_info.input_len,
                'prompt': group.first_seq.get_prompt_len(),
                'generated': group.first_seq.get_output_len(),
                'max_tokens': group.sampling_params.max_tokens,
                'prefill_tokens': (group.get_num_uncomputed_tokens()
                                   if group.is_prefill() else 0),
                'arrival': group.arrival_time,
            } for group in chain_groups]
            slack = meta['deadline'] - now
            estimate = self.model.estimate(
                meta, stage, views, slack, seconds)
            score = estimate['score']
            goal = {**estimate, 'chain': cid, 'stage': stage,
                    'score': score, 'deadline': meta['deadline'],
                    'arrival': min(group.arrival_time
                                   for group in chain_groups),
                    'members': views}
            for group in chain_groups:
                if slack > 0 and estimate['probability'] > 0:
                    priority = (0, -score, meta['deadline'],
                                group.arrival_time)
                else:
                    priority = (2, meta['deadline'], group.arrival_time)
                self.priorities[group.request_id] = priority
            result.append(goal)
        return result


class NativeChainScheduler(SLOScheduler):
    fit_model = MODEL
    ablation_config = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = merge_config(DEFAULT_CONFIG, self.ablation_config)
        self.ablation = cfg
        self.model = self.fit_model.fork(
            masked_widths=cfg.get('masked_widths') or None,
            include_future_work=bool(cfg.get('include_future_work', True)),
            include_future_critical=bool(cfg.get('include_future_critical', True)),
        )
        self.policy = ChainCompletionPolicy(self.model)
        self.selected = set()
        self.rows = []
        self.last_plan = -int(cfg['periodic_replan_ticks'])
        self.last_members = None
        self.last_planned_members = None
        self._last_plan_selected_live_count = 0
        self._standby_filtered_present = False
        self.last_recorded_selected = None
        self.base_max_num_seqs = self.scheduler_config.max_num_seqs
        self.fast_expired_drain = False
        self.drain_key = None
        self.v47_counts = Counter()
        self.decision_sink = None
        self.decision_id = 0
        self._decode_intervals = deque(maxlen=128)
        self._token_seconds_ema = None
        self._token_seconds_alpha = 0.04
        self._last_step_now = None
        self._last_step_was_decode = False
        self._residency_baseline = {}
        self.admitted_chains = {}
        self.standby_goals = []

    def _group_kv_blocks(self, group):
        return blocks({
            'prompt': group.first_seq.get_prompt_len(),
            'generated': group.first_seq.get_output_len(),
            'max_tokens': group.sampling_params.max_tokens,
        }, self.cache_config.block_size)

    def _prune_admitted_chains(self, now):
        if not self.admitted_chains:
            return
        for cid in list(self.admitted_chains):
            meta = self.policy.chains.get(cid)
            if (meta is None or meta['finished'] or meta['aborted'] or
                    meta['deadline'] <= now):
                del self.admitted_chains[cid]

    def _update_plan_caches(self, goals, incumbent_chains, continued_chains, now):
        if self.selected is None:
            self.admitted_chains.clear()
            self.standby_goals = []
            self._standby_filtered_present = False
            return
        self._prune_admitted_chains(now)
        live_row_cids = {row['chain'] for row in self.rows}
        admitted_now = {
            row['chain']: float(row['score'])
            for row in self.rows
            if row.get('selected') and row.get('probability', 0.0) > 0.0
        }
        # Any chain live in this plan that was NOT positively admitted loses
        # incumbent fast-track status; chains transiently between stages (not
        # in live_row_cids) retain status until finished/aborted/expired.
        for cid in list(self.admitted_chains):
            if cid in live_row_cids and cid not in admitted_now:
                del self.admitted_chains[cid]
        self.admitted_chains.update(admitted_now)
        for row in self.rows:
            meta = self.policy.chains.get(row['chain'])
            if (meta is not None and meta.get('stage_done_monotonic') is not None
                    and row['stage'] == meta.get('next_stage_id')):
                if row.get('selected') or row['chain'] not in self.admitted_chains:
                    meta['stage_done_monotonic'] = None

        goal_arrival = {goal['chain']: goal['arrival'] for goal in goals}
        inc_factor = max(1.0, float(self.ablation['incumbent_density_factor']))
        cont_factor = max(
            inc_factor, float(self.ablation['continued_incumbent_factor']))
        min_ratio = max(0.0, float(self.ablation['standby_min_score_ratio']))
        admitted_st0_scores = [
            float(row['score']) for row in self.rows
            if (row.get('selected') and row.get('probability', 0.0) > 0.0 and
                row['stage'] == 0 and float(row.get('score') or 0.0) > 0.0)
        ]
        st0_floor = (min_ratio * min(admitted_st0_scores)
                     if admitted_st0_scores and min_ratio > 0.0 else 0.0)
        standby = []
        filtered_any = False
        for row in self.rows:
            if (row.get('probability', 0.0) > 0.0 and
                    row.get('slack_seconds', 0.0) > 0.0 and
                    row['deadline'] > now and
                    len(row.get('selected') or ()) < len(row.get('members') or ())):
                cid = row['chain']
                raw_score = float(row['score'])
                if (row['stage'] == 0 and st0_floor > 0.0 and
                        raw_score < st0_floor):
                    self.v47_counts['standby_low_score_filtered'] += 1
                    filtered_any = True
                    continue
                boost = (cont_factor if cid in continued_chains else
                         (inc_factor if cid in incumbent_chains else 1.0))
                eff_score = raw_score * boost
                standby.append({
                    'chain': cid,
                    'stage': row['stage'],
                    'deadline': row['deadline'],
                    'score': raw_score,
                    'eff_score': eff_score,
                    'arrival': goal_arrival.get(cid, 0.0),
                    'critical_min_seconds': row.get('critical_min_seconds'),
                    'plan_monotonic': now,
                })
        standby.sort(key=lambda item: (
            -item['eff_score'], item['deadline'], item['arrival']))
        self.standby_goals = standby
        self._standby_filtered_present = filtered_any

    def _fast_track_incumbents(self, groups, live, protected_requests,
                               capacity, now):
        """O(1) stage continuation for already-admitted active chains."""
        if not self.admitted_chains or self.selected is None:
            return
        self._prune_admitted_chains(now)
        if not self.admitted_chains:
            return
        live_selected = (set(self.selected) | protected_requests) & live
        max_seqs = self.scheduler_config.max_num_seqs
        # Preserve empty_trigger full replan when the working set is empty.
        if not live_selected or len(live_selected) >= max_seqs:
            return

        by_cid = {}
        for group in groups:
            cid = group.collection_id
            if cid in self.admitted_chains:
                by_cid.setdefault(cid, []).append(group)

        candidates = []
        for cid, cid_groups in by_cid.items():
            meta = self.policy.chains.get(cid)
            if (meta is None or meta['finished'] or meta['aborted'] or
                    meta['deadline'] <= now):
                continue
            stage = cid_groups[0].request_info.stage_id
            if any(g.request_info.stage_id != stage for g in cid_groups):
                continue
            pending = [g for g in cid_groups if g.request_id not in live_selected]
            if not pending:
                continue
            has_selected_sibling = len(pending) < len(cid_groups)
            is_successor_stage = stage > 0 and bool(meta['observed'])
            if not (is_successor_stage or has_selected_sibling):
                continue
            candidates.append((cid, stage, meta, cid_groups, pending))

        if not candidates:
            return

        candidates.sort(key=lambda item: (
            -self.admitted_chains[item[0]], item[2]['deadline'], item[0]))
        cfg = self.ablation
        use_kv = bool(cfg['enable_kv_budget'])
        use_cohort = bool(cfg['enable_cohort_admission'])
        used_kv = sum(self._group_kv_blocks(g) for g in groups
                      if g.request_id in live_selected)

        for cid, stage, meta, cid_groups, pending in candidates:
            if len(live_selected) >= max_seqs:
                break
            pending.sort(key=lambda g: g.arrival_time)
            if use_cohort and stage < len(meta['widths']):
                expected_width = meta['widths'][stage]
                done_in_stage = len(meta['observed'].get(stage, {}))
                if len(cid_groups) + done_in_stage < expected_width:
                    # Wait 1 tick for remaining siblings of this stage to arrive
                    # so multi-member stages enter atomically as a Cohort.
                    continue
            added = []
            if use_cohort:
                need_kv = sum(self._group_kv_blocks(g) for g in pending)
                if (len(live_selected) + len(pending) <= max_seqs and
                        (not use_kv or used_kv + need_kv <= capacity)):
                    added = list(pending)
                    used_kv += need_kv
            else:
                for g in pending:
                    if len(live_selected) + len(added) >= max_seqs:
                        break
                    charge = self._group_kv_blocks(g)
                    if not use_kv or used_kv + charge <= capacity:
                        added.append(g)
                        used_kv += charge
            if added:
                added_ids = {g.request_id for g in added}
                self.selected = (set(self.selected) & live) | added_ids
                live_selected.update(added_ids)
                if self.last_planned_members is not None:
                    self.last_planned_members.update(added_ids)
                score = self.admitted_chains[cid]
                for g in added:
                    self.policy.priorities[g.request_id] = (
                        0, -score, meta['deadline'], g.arrival_time)
                meta['stage_done_monotonic'] = None
                self.v47_counts['fast_track_chains'] += 1
                self.v47_counts['fast_track_members'] += len(added)

    def _in_flight_handoff_slots(self, groups, live_selected, now,
                                 ttl_seconds=0.12):
        """Count slots transiently held (<=120ms) for active incumbents' in-flight next stage."""
        if not self.admitted_chains or not self.ablation['enable_fast_track_continuation']:
            return 0
        reserved = 0
        for cid in self.admitted_chains:
            meta = self.policy.chains.get(cid)
            if (meta is None or meta['finished'] or meta['aborted'] or
                    meta['deadline'] <= now):
                continue
            done_ts = meta.get('stage_done_monotonic')
            if done_ts is None:
                continue
            if now - done_ts > ttl_seconds:
                meta['stage_done_monotonic'] = None
                continue
            next_stage = meta.get('next_stage_id')
            if next_stage is None or next_stage <= 0 or next_stage >= len(meta['widths']):
                continue
            prev_w = meta['widths'][next_stage - 1]
            next_w = meta['widths'][next_stage]
            done_next = len(meta['observed'].get(next_stage, {}))
            already_sel = sum(
                1 for g in groups
                if g.collection_id == cid and g.request_info.stage_id == next_stage
                and g.request_id in live_selected)
            need = max(0, min(prev_w, next_w) - done_next - already_sel)
            reserved += need
        return reserved

    def _refill_from_standby(self, groups, live, protected_requests,
                             capacity, now):
        """O(k) cached-plan standby promotion when completions free batch slots."""
        if not self.standby_goals or self.selected is None:
            return
        live_selected = (set(self.selected) | protected_requests) & live
        reserved_handoff = self._in_flight_handoff_slots(
            groups, live_selected, now)
        max_seqs = max(0, self.scheduler_config.max_num_seqs - reserved_handoff)
        if len(live_selected) >= max_seqs:
            if reserved_handoff:
                self.v47_counts['handoff_reserved_ticks'] += 1
            return

        groups_by_cid = {}
        for group in groups:
            groups_by_cid.setdefault(group.collection_id, []).append(group)

        cfg = self.ablation
        use_kv = bool(cfg['enable_kv_budget'])
        use_cohort = bool(cfg['enable_cohort_admission'])
        used_kv = sum(self._group_kv_blocks(g) for g in groups
                      if g.request_id in live_selected)

        remaining = []
        for entry in self.standby_goals:
            if len(live_selected) >= max_seqs:
                remaining.append(entry)
                continue
            cid = entry['chain']
            meta = self.policy.chains.get(cid)
            if (meta is None or meta['finished'] or meta['aborted'] or
                    meta['deadline'] <= now):
                self.v47_counts['standby_expired_skips'] += 1
                continue
            cmin = entry.get('critical_min_seconds')
            if cmin is not None and (meta['deadline'] - now) < cmin:
                self.v47_counts['standby_infeasible_skips'] += 1
                continue
            cid_groups = groups_by_cid.get(cid)
            if not cid_groups:
                continue
            stage = entry['stage']
            if any(g.request_info.stage_id != stage for g in cid_groups):
                continue
            pending = sorted(
                (g for g in cid_groups if g.request_id not in live_selected),
                key=lambda g: g.arrival_time)
            if not pending:
                continue
            if use_cohort and stage < len(meta['widths']):
                expected_width = meta['widths'][stage]
                done_in_stage = len(meta['observed'].get(stage, {}))
                if len(cid_groups) + done_in_stage < expected_width:
                    remaining.append(entry)
                    continue
            added = []
            if use_cohort:
                need_kv = sum(self._group_kv_blocks(g) for g in pending)
                if (len(live_selected) + len(pending) <= max_seqs and
                        (not use_kv or used_kv + need_kv <= capacity)):
                    added = list(pending)
                    used_kv += need_kv
                elif not live_selected:
                    for g in pending:
                        if len(added) >= max_seqs:
                            break
                        charge = self._group_kv_blocks(g)
                        if not added or not use_kv or used_kv + charge <= capacity:
                            added.append(g)
                            used_kv += charge
                else:
                    remaining.append(entry)
                    continue
            else:
                for g in pending:
                    if len(live_selected) + len(added) >= max_seqs:
                        break
                    charge = self._group_kv_blocks(g)
                    if ((not live_selected and not added) or not use_kv or
                            used_kv + charge <= capacity):
                        added.append(g)
                        used_kv += charge
                if len(added) < len(pending):
                    remaining.append(entry)
            if added:
                added_ids = {g.request_id for g in added}
                self.selected = (set(self.selected) & live) | added_ids
                live_selected.update(added_ids)
                self.admitted_chains[cid] = entry['score']
                for g in added:
                    self.policy.priorities[g.request_id] = (
                        0, -entry['score'], meta['deadline'], g.arrival_time)
                self.v47_counts['standby_refill_chains'] += 1
                self.v47_counts['standby_refill_members'] += len(added)
        self.standby_goals = remaining

    def _decode_token_seconds(self):
        if len(self._decode_intervals) >= 8:
            recent = list(self._decode_intervals)[-32:]
            recent_med = statistics.median(recent)
            ema = (self._token_seconds_ema
                   if self._token_seconds_ema is not None else recent_med)
            blended = 0.70 * ema + 0.30 * recent_med
            return max(.01, min(.2, blended))
        return max(.01, min(.2, self.policy._get_interval_time()))

    def _emit(self, event):
        if self.decision_sink is not None:
            self.decision_sink({
                'decision_id': self.decision_id,
                'monotonic': time.perf_counter(), **event,
            })

    def _stop_dull_scheduling(self):
        if not self.running and (self.waiting or self.swapped):
            self.v47_counts['idle_with_pending'] += 1
        return []

    def abort_seq_group(self, request_id):
        request_ids = {request_id} if isinstance(request_id, str) else set(request_id)
        for queue in (self.waiting, self.running, self.swapped):
            for group in list(queue):
                if group.request_id in request_ids:
                    self.policy.mark_aborted(group)
        return super().abort_seq_group(request_id)

    def _mark_ignored(self, result):
        for group in getattr(result, 'ignored_seq_groups', ()) or ():
            self.policy.mark_aborted(group, technical=True)

    def _restore_drain_limits(self):
        if self.fast_expired_drain:
            self.scheduler_config.max_num_seqs = self.pre_drain_max_num_seqs
            self.fast_expired_drain = False
            self.drain_key = None
            self.selected = set()
            self.admitted_chains.clear()
            self.standby_goals = []
            self.last_plan = (self.policy.num_schedule_count -
                              int(self.ablation['periodic_replan_ticks']))
            self.last_members = None
            self.last_planned_members = None
            self._last_plan_selected_live_count = 0
            self._standby_filtered_present = False
            self.v47_counts['expired_drain_exits'] += 1

    def _expired_drain(self, groups, live, tick):
        if not self.fast_expired_drain:
            self.pre_drain_max_num_seqs = self.scheduler_config.max_num_seqs
            self.fast_expired_drain = True
            self.policy.priorities.clear()
            self.v47_counts['expired_drain_entries'] += 1
        self.policy.draining = True
        self.selected = None
        self.rows = []
        self.admitted_chains.clear()
        self.standby_goals = []
        self.last_planned_members = None
        self._last_plan_selected_live_count = 0
        self._standby_filtered_present = False
        key = (self.policy.membership_epoch, tick // 50)
        if key != self.drain_key:
            capacity = (self.block_manager.num_total_gpu_blocks -
                        self.block_manager.watermark_blocks)
            used = slots = 0

            def cost(group):
                return blocks({
                    'prompt': group.first_seq.get_prompt_len(),
                    'generated': group.first_seq.get_output_len(),
                    'max_tokens': group.sampling_params.max_tokens,
                }, self.cache_config.block_size)

            for group in self.running:
                used += cost(group)
                slots += 1
            limit = max(self.base_max_num_seqs,
                        min(128, self.scheduler_config.max_num_batched_tokens))
            for group in list(self.swapped) + list(self.waiting):
                charge = cost(group)
                if slots >= limit or used + charge > capacity:
                    break
                used += charge
                slots += 1
            self.scheduler_config.max_num_seqs = min(
                limit, max(self.base_max_num_seqs, slots))
            self.drain_key = key
            self.v47_counts['drain_capacity_refreshes'] += 1
        self.last_members = live
        self.last_recorded_selected = frozenset(live)
        self.v47_counts['expired_drain_ticks'] += 1
        result = self._schedule_chunked_prefill()
        self._mark_ignored(result)
        return result

    def _free_swapped_seq_safely(self, seq):
        """Release a SWAPPED sequence's CPU physical blocks without cross-pool corruption.

        In vLLM's NaiveBlockAllocator, swap_out(GPU->CPU) keeps the GPU-owned
        Block object (carrying its GPU pool_id) and assigns a CPU physical
        block_id to block.block_id. Calling block_manager.free(seq) directly
        frees block.pool_id into CPU_allocator._block_pool._free_ids,
        corrupting both pools. Releasing the physical CPU block_id with
        keep_block_object=True and returning the object to block._allocator's
        own _block_pool keeps both GPU and CPU pools strictly intact.
        """
        bm = self.block_manager
        block_tables = getattr(bm, 'block_tables', None)
        bm_alloc = getattr(bm, 'block_allocator', None)
        id_to_alloc = getattr(bm_alloc, '_block_ids_to_allocator', None)
        if block_tables is None or id_to_alloc is None:
            bm.free(seq)
            return
        seq_id = seq.seq_id
        if seq_id not in block_tables:
            return
        table = block_tables[seq_id]
        last_access = getattr(bm, '_last_access_blocks_tracker', None)
        if last_access is not None:
            last_access.update_seq_blocks_last_access(
                seq_id, table.physical_block_ids)
            last_access.remove_seq(seq_id)
        computed = getattr(bm, '_computed_blocks_tracker', None)
        if computed is not None:
            computed.remove_seq(seq_id)
        for block in list(table.blocks):
            if NullBlock and isinstance(block, NullBlock):
                continue
            block_id = getattr(block, 'block_id', None)
            if block_id is None:
                continue
            phys_alloc = id_to_alloc.get(block_id)
            obj_alloc = getattr(block, '_allocator', None)
            if (phys_alloc is not None and obj_alloc is not None and
                    phys_alloc is not obj_alloc and
                    hasattr(obj_alloc, '_block_pool')):
                phys_alloc.free(block, keep_block_object=True)
                obj_alloc._block_pool.free_block(block)
            else:
                bm_alloc.free(block)
        table._blocks.reset()
        del block_tables[seq_id]

    def _reclaim_swapped_group(self, group):
        seqs = group.get_seqs()
        if len(seqs) != 1 or any(seq.status != SequenceStatus.SWAPPED
                                 for seq in seqs):
            return False
        if hasattr(group, 'concord_metrics'):
            group.concord_metrics.reset()
        for seq in seqs:
            seq.status = SequenceStatus.WAITING
            self._free_swapped_seq_safely(seq)
            seq.reset_state_for_recompute()
        return True

    def _record_step_timing(self, result, end_now):
        scheduled = bool(getattr(result, 'scheduled_seq_groups', None))
        prefills = int(getattr(result, 'num_prefill_groups', 0))
        swapping = bool(getattr(result, 'blocks_to_swap_in', None) or
                        getattr(result, 'blocks_to_swap_out', None))
        self._last_step_was_decode = scheduled and prefills == 0 and not swapping
        self._last_step_now = end_now

    def _schedule(self):
        now = time.perf_counter()
        if self._last_step_was_decode and self._last_step_now is not None:
            dt = now - self._last_step_now
            if dt >= 0.002:
                clamped = min(.2, dt)
                self._decode_intervals.append(clamped)
                if self._token_seconds_ema is None:
                    if len(self._decode_intervals) >= 8:
                        self._token_seconds_ema = statistics.median(
                            self._decode_intervals)
                else:
                    alpha = self._token_seconds_alpha
                    self._token_seconds_ema = (
                        (1.0 - alpha) * self._token_seconds_ema +
                        alpha * clamped)
        self.policy.update_schedule_count()
        self.free_finished_seq_groups()
        groups = list(self.running) + list(self.waiting) + list(self.swapped)
        live = {group.request_id for group in groups}
        if groups and not self.policy.has_live_credit(now):
            result = self._expired_drain(groups, live,
                                         self.policy.num_schedule_count)
            self._record_step_timing(result, time.perf_counter())
            return result
        self._restore_drain_limits()

        if not live:
            self.selected = set()
            self.rows = []
            self.admitted_chains.clear()
            self.standby_goals = []
            self.policy.draining = False
            self.last_members = set()
            self.last_planned_members = None
            self._last_plan_selected_live_count = 0
            self._standby_filtered_present = False
            self.last_recorded_selected = frozenset()
            result = self._schedule_chunked_prefill()
            self._mark_ignored(result)
            self._record_step_timing(result, time.perf_counter())
            return result

        cfg = self.ablation
        # Bounded hard residency protection P_t (Q tokens per running episode).
        running_ids = {group.request_id for group in self.running}
        if self._residency_baseline:
            for rid in list(self._residency_baseline):
                if rid not in running_ids:
                    del self._residency_baseline[rid]
        protected_requests = set()
        if cfg['enable_residency_protection']:
            q_limit = int(cfg['protection_tokens'])
            for group in self.running:
                rid = group.request_id
                out_len = group.first_seq.get_output_len()
                if rid not in self._residency_baseline:
                    self._residency_baseline[rid] = out_len
                meta = self.policy.chains.get(group.collection_id)
                if (meta is not None and meta['deadline'] > now and
                        out_len - self._residency_baseline[rid] < q_limit):
                    protected_requests.add(rid)

        capacity = (self.block_manager.num_total_gpu_blocks -
                    self.block_manager.watermark_blocks)
        if (cfg['enable_fast_track_continuation'] and
                cfg['enable_workset_filter'] and not self.policy.draining):
            self._fast_track_incumbents(
                groups, live, protected_requests, capacity, now)

        tick = self.policy.num_schedule_count
        # Track arrivals relative to the last EXECUTED full plan (not last tick)
        # so arrivals during cooldown or while full are never silently dropped
        # once cooldown expires and batch capacity frees up.
        planned_members = (self.last_planned_members
                           if self.last_planned_members is not None
                           else set())
        new_groups = [group for group in groups
                      if group.request_id not in planned_members]
        new_root_groups = [
            group for group in new_groups
            if (group.request_info.stage_id == 0 and
                not self.policy.chains.get(group.collection_id, {}).get('observed'))
        ]
        new_successor_groups = [
            group for group in new_groups
            if (group.request_info.stage_id > 0 or
                bool(self.policy.chains.get(group.collection_id, {}).get('observed')))
        ]

        # D3 event-driven replanning: throttled underfull-arrival (retaining
        # unplanned arrivals across cooldown/full-batch ticks) + one-shot
        # standby-exhaustion guard + empty-working-set + optional periodic.
        eligible_new = (new_groups if cfg['underfull_arrival_include_successors']
                        else new_root_groups)
        live_selected_count = (len(self.selected & live)
                               if self.selected else 0)
        underfull = (not self.selected or
                     live_selected_count < self.scheduler_config.max_num_seqs)
        cooldown_ready = (
            tick - self.last_plan >= int(cfg['underfull_arrival_cooldown_ticks']))
        arrival = self.last_planned_members is not None and bool(eligible_new)
        underfull_arrival = arrival and cooldown_ready and underfull
        standby_exhausted = (
            self._standby_filtered_present and
            not self.standby_goals and
            cooldown_ready and underfull and
            live_selected_count < len(live) and
            live_selected_count < self._last_plan_selected_live_count)
        arrival_trigger = (
            cfg['enable_underfull_arrival_replan'] and
            (underfull_arrival or standby_exhausted))
        periodic_trigger = (
            cfg['enable_periodic_replan'] and
            tick - self.last_plan >= int(cfg['periodic_replan_ticks']))
        empty_trigger = (
            cfg['enable_empty_replan'] and bool(live) and
            ((self.selected is not None and not (self.selected & live)) or
             (not self.last_members and bool(live))))
        init_trigger = self.last_members is None and bool(live)
        replan = (periodic_trigger or empty_trigger or
                  arrival_trigger or init_trigger)

        if replan:
            token_seconds = self._decode_token_seconds()
            goals = (self.policy.goals(groups, now, token_seconds=token_seconds)
                     if groups else [])
            selected_chains = ({group.collection_id for group in groups
                                if group.request_id in self.selected}
                               if self.selected else set())
            continued_chains = {
                group.collection_id for group in groups
                if bool(self.policy.chains.get(group.collection_id, {}).get('observed'))
            }
            incumbent_chains = ({group.collection_id for group in self.running} |
                                selected_chains)
            self.selected, self.rows = select(
                goals, capacity, self.scheduler_config.max_num_seqs,
                self.cache_config.block_size,
                incumbent_chains=incumbent_chains,
                incumbent_factor=float(cfg['incumbent_density_factor']),
                continued_chains=continued_chains,
                continued_incumbent_factor=float(cfg['continued_incumbent_factor']),
                protected_requests=(protected_requests
                                    if cfg['enable_residency_protection'] else None),
                use_kv_budget=cfg['enable_kv_budget'],
                use_cohort=cfg['enable_cohort_admission'])
            self.policy.draining = self.selected is None
            self._update_plan_caches(goals, incumbent_chains, continued_chains, now)
            self.last_plan = tick
            self.last_planned_members = set(live)
            self._last_plan_selected_live_count = (
                len(self.selected & live) if self.selected is not None else len(live))
            self.v47_counts['plans'] += 1
            self.v47_counts['underfull_arrival_replans'] += int(arrival_trigger)
            if standby_exhausted and not underfull_arrival:
                self.v47_counts['standby_exhausted_replans'] += 1
            if arrival_trigger:
                self.v47_counts['underfull_root_arrival_replans'] += int(
                    bool(new_root_groups))
                self.v47_counts['underfull_successor_arrival_replans'] += int(
                    bool(new_successor_groups) and
                    bool(cfg['underfull_arrival_include_successors']))
            self.v47_counts['periodic_replans'] += int(periodic_trigger)
            self.v47_counts['empty_replans'] += int(empty_trigger)
            self.v47_counts['protected_member_plans'] += len(protected_requests)
            self.v47_counts['empty_selected_replans'] += int(
                self.selected is not None and not self.selected)
            self._emit({
                'kind': 'plan', 'tick': tick,
                'selected': (sorted(self.selected)
                             if self.selected is not None else None),
                'rows': self.rows,
            })
            self.decision_id += 1
        elif (cfg['enable_standby_refill'] and
              cfg['enable_workset_filter'] and not self.policy.draining):
            self._refill_from_standby(
                groups, live, protected_requests, capacity, now)

        if not cfg['enable_workset_filter'] or self.policy.draining:
            selected = set(live)
        else:
            selected = (set(self.selected) | protected_requests) & live
        if replan or live != self.last_members or \
                frozenset(selected) != self.last_recorded_selected:
            self.last_members = live
            self.last_recorded_selected = frozenset(selected)

        swaps = []
        preemptions = 0
        if cfg['enable_workset_filter'] and not self.policy.draining:
            # First reclaim CPU swap blocks held by SWAPPED chains that became
            # expired or hopeless after being swapped out (zero GPU memcpy).
            if cfg['enable_swap_leak_fix'] and self.swapped:
                for group in list(self.swapped):
                    if group.request_id in selected:
                        continue
                    meta = self.policy.chains.get(group.collection_id)
                    expired = meta is not None and meta['deadline'] <= now
                    prio = self.policy.get_priority(group)
                    hopeless = (bool(selected) and isinstance(prio, tuple) and
                                len(prio) > 0 and prio[0] >= 2)
                    if not (expired or hopeless):
                        continue
                    if self._reclaim_swapped_group(group):
                        self.swapped.remove(group)
                        self.waiting.append(group)
                        self.v47_counts['swapped_reclaims'] += 1
                        self.v47_counts['recomputes'] += 1

            pending_selected = any(
                group.request_id in selected
                for queue in (self.waiting, self.swapped) for group in queue)
            for group in sorted(list(self.running),
                                key=self.policy.get_priority, reverse=True):
                if (group.request_id in selected or
                        preemptions >= self.max_swaps_per_iter):
                    continue
                meta = self.policy.chains.get(group.collection_id)
                expired = meta is not None and meta['deadline'] <= now
                prio = self.policy.get_priority(group)
                hopeless = (bool(selected) and isinstance(prio, tuple) and
                            len(prio) > 0 and prio[0] >= 2)
                can_swap = self.block_manager.can_swap_out(group)
                if cfg['enable_swap_leak_fix']:
                    # Expired/unreachable running chains force RECOMPUTE to prevent CPU swap leaks.
                    can_swap = can_swap and (not expired) and (not hopeless)
                if not expired and not hopeless and not pending_selected and not can_swap:
                    continue
                mode = (PreemptionMode.SWAP
                        if can_swap
                        else PreemptionMode.RECOMPUTE)
                mode = self._preempt(group, swaps, mode)
                self.running.remove(group)
                if mode == PreemptionMode.SWAP:
                    self.swapped.append(group)
                    self.v47_counts['swaps'] += 1
                else:
                    self.waiting.append(group)
                    self.v47_counts['recomputes'] += 1
                preemptions += 1
                self.v47_counts['preemptions'] += 1
        if swaps or preemptions:
            result = SchedulerOutputs([], 0, 0, [], swaps, [], [], 0,
                                      len(self.running), preemptions)
            self._record_step_timing(result, time.perf_counter())
            return result

        if not cfg['enable_workset_filter']:
            self.waiting = deque(sorted(self.waiting, key=self.policy.get_priority))
            self.swapped = deque(sorted(self.swapped, key=self.policy.get_priority))
            self.running = deque(sorted(self.running, key=self.policy.get_priority))
            result = self._schedule_chunked_prefill()
            self._mark_ignored(result)
            self._record_step_timing(result, time.perf_counter())
            return result

        hidden_waiting = [group for group in self.waiting
                          if group.request_id not in selected]
        hidden_swapped = [group for group in self.swapped
                          if group.request_id not in selected]
        self.waiting = deque(group for group in self.waiting
                             if group.request_id in selected)
        self.swapped = deque(sorted(
            (group for group in self.swapped
             if group.request_id in selected), key=self.policy.get_priority))
        self.running = deque(sorted(self.running,
                                    key=self.policy.get_priority))
        try:
            result = self._schedule_chunked_prefill()
        finally:
            self.waiting.extend(hidden_waiting)
            self.swapped.extend(hidden_swapped)
        self._mark_ignored(result)
        self._record_step_timing(result, time.perf_counter())
        return result


def install(server, output_dir=None):
    from .install import install as install_runtime
    return install_runtime(server, output_dir)
