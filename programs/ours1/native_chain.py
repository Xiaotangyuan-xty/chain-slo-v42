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
    'enable_periodic_replan': True,
    'periodic_replan_ticks': 50,
    'enable_empty_replan': True,
    'enable_workset_filter': True,
    'enable_kv_budget': True,
    'enable_cohort_admission': True,
    'enable_residency_protection': True,
    'protection_tokens': 32,
    'enable_swap_leak_fix': True,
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
                meta['neighbor_cache'].clear()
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
        )
        self.policy = ChainCompletionPolicy(self.model)
        self.selected = set()
        self.rows = []
        self.last_plan = -int(cfg['periodic_replan_ticks'])
        self.last_members = None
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
            self.last_plan = (self.policy.num_schedule_count -
                              int(self.ablation['periodic_replan_ticks']))
            self.last_members = None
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
            self.policy.draining = False
            self.last_members = set()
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

        tick = self.policy.num_schedule_count
        last_members = self.last_members or set()
        new_groups = [group for group in groups
                      if group.request_id not in last_members]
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
        selected_chains = ({group.collection_id for group in groups
                            if group.request_id in self.selected}
                           if self.selected else set())

        # D3 streamlined replanning: unified throttled underfull-arrival (root +
        # optional successor, gated by cooldown & underfull working set) +
        # periodic=50 + empty. Unthrottled per-sibling replan storms are removed.
        eligible_new = (new_groups if cfg['underfull_arrival_include_successors']
                        else new_root_groups)
        arrival = self.last_members is not None and bool(eligible_new)
        underfull_arrival = (
            arrival and
            tick - self.last_plan >= int(cfg['underfull_arrival_cooldown_ticks']) and
            (not self.selected or
             len(self.selected & live) < self.scheduler_config.max_num_seqs))
        arrival_trigger = cfg['enable_underfull_arrival_replan'] and underfull_arrival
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

        capacity = (self.block_manager.num_total_gpu_blocks -
                    self.block_manager.watermark_blocks)
        if replan:
            token_seconds = self._decode_token_seconds()
            goals = (self.policy.goals(groups, now, token_seconds=token_seconds)
                     if groups else [])
            continued_chains = {
                group.collection_id for group in groups
                if bool(self.policy.chains.get(group.collection_id, {}).get('observed'))
            }
            incumbent_chains = ({group.collection_id for group in self.running} |
                                selected_chains | continued_chains)
            self.selected, self.rows = select(
                goals, capacity, self.scheduler_config.max_num_seqs,
                self.cache_config.block_size,
                incumbent_chains=incumbent_chains,
                incumbent_factor=self.model.incumbent_factor,
                protected_requests=(protected_requests
                                    if cfg['enable_residency_protection'] else None),
                use_kv_budget=cfg['enable_kv_budget'],
                use_cohort=cfg['enable_cohort_admission'])
            self.policy.draining = self.selected is None
            self.last_plan = tick
            self.v47_counts['plans'] += 1
            self.v47_counts['underfull_arrival_replans'] += int(arrival_trigger)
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
