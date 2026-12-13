"""Pure frozen natural-EOS FIT chain forecasting with domain-level fallback."""
from collections import Counter, OrderedDict
import hashlib
import json
import math
from pathlib import Path
import time


DEFAULT_MODEL = {
    'neighbors': 32,
    'service_safety_factor': 1.08,
    'prefill_tokens_per_decode_unit': 256.,
    'interstage_gap_decode_units': 24.,
    'forecast_guard_decode_units': 25.,
    'incumbent_density_factor': 1.25,
}


def topology_key(meta):
    return (meta.get('chain_domain'), int(meta['stages']),
            tuple(int(width) for width in meta['widths']))


def record_topology(record):
    return (record.get('domain'), len(record['stages']),
            tuple(len(stage['outputs']) for stage in record['stages']))


def topology_json(key):
    return [key[0], key[1], list(key[2])]


class StageForecaster:
    """Frozen natural-EOS donor forecaster with exact-topology retrieval and domain fallback."""

    def __init__(self, model=None, future_cache_capacity=8192,
                 static_cache_capacity=4096, *, masked_widths=None,
                 include_future_work=True, include_future_critical=True,
                 include_future_credit=True, kv_bw_crossover=None):
        self.model = dict(DEFAULT_MODEL)
        self.model.update(model or {})
        self.records = list(self.model.get('records', []))
        self.fit_records = self.records
        self.masked_widths = {tuple(int(w) for w in item)
                              for item in (masked_widths or ())}
        self.include_future_work = bool(include_future_work)
        self.include_future_critical = bool(include_future_critical)
        self.include_future_credit = bool(include_future_credit)
        self.kv_bw_crossover = (
            float(kv_bw_crossover)
            if kv_bw_crossover is not None and float(kv_bw_crossover) > 0
            else None
        )
        self.k = int(self.model['neighbors'])
        self.prefill_unit = float(self.model['prefill_tokens_per_decode_unit'])
        self.gap_units = float(self.model['interstage_gap_decode_units'])
        self.guard_units = float(self.model['forecast_guard_decode_units'])
        self.factor = float(self.model['service_safety_factor'])
        self.incumbent_factor = float(self.model.get('incumbent_density_factor', 1.25))

        self.features = {}
        self.fit_by_topology = {}
        self.fit_by_domain = {}
        self.fit_counts = Counter()
        self.active_fit_record_count = 0
        for row in self.records:
            rtop = record_topology(row)
            if rtop[2] in self.masked_widths:
                continue
            self.active_fit_record_count += 1
            self.features[row['id']] = self._make_features(row)
            self.fit_by_topology.setdefault(rtop, []).append(row)
            self.fit_by_domain.setdefault(row.get('domain'), []).append(row)
            self.fit_counts[rtop] += 1

        self.future_cache = OrderedDict()
        self.future_cache_capacity = future_cache_capacity
        self.static_eval_cache = OrderedDict()
        self.static_cache_capacity = static_cache_capacity
        self.stats = Counter()
        self.fit_path = None
        self.fit_sha256 = self.model.get('fit_sha256')

    @classmethod
    def load(cls, path, *, missing_ok=False, **kwargs):
        path = Path(path)
        if not path.exists():
            if not missing_ok:
                raise FileNotFoundError(path)
            value = cls(kwargs.pop('model', None), **kwargs)
        else:
            raw = path.read_bytes()
            value = cls(json.loads(raw), **kwargs)
            value.fit_sha256 = hashlib.sha256(raw).hexdigest()
        value.fit_path = path
        return value

    def fork(self, *, masked_widths=None, include_future_work=None,
             include_future_critical=None, include_future_credit=None,
             kv_bw_crossover=None):
        value = type(self)(
            self.model,
            future_cache_capacity=self.future_cache_capacity,
            static_cache_capacity=self.static_cache_capacity,
            masked_widths=(
                self.masked_widths if masked_widths is None
                else masked_widths),
            include_future_work=(
                self.include_future_work if include_future_work is None
                else include_future_work),
            include_future_critical=(
                self.include_future_critical if include_future_critical is None
                else include_future_critical),
            include_future_credit=(
                self.include_future_credit if include_future_credit is None
                else include_future_credit),
            kv_bw_crossover=(
                self.kv_bw_crossover if kv_bw_crossover is None
                else kv_bw_crossover),
        )
        value.fit_path = self.fit_path
        value.fit_sha256 = self.fit_sha256
        return value

    @staticmethod
    def _make_features(row):
        return [(math.log1p(sum(stage['inputs'])),
                 math.log1p(max(stage['outputs'])), len(stage['outputs']))
                for stage in row['stages']]

    def _feature(self, row):
        return self.features[row['id']]

    def neighbors(self, meta, stage, views):
        observed, widths = meta['observed'], meta['widths']
        current = {i: z['declared_input']
                   for i, z in observed.get(stage, {}).items()}
        current.update({v['member']: v['declared_input'] for v in views})
        key = topology_key(meta)
        signature = (key,
                     tuple(sorted(current.items())),
                     tuple((sid, tuple((i, z['declared_input'], z['output'])
                           for i, z in sorted(members.items())))
                           for sid, members in sorted(observed.items())
                           if sid < stage))
        cached = meta['neighbor_cache'].get(stage)
        if cached is not None and cached[0] == signature:
            self.stats['neighbor_cache_hits'] += 1
            return cached[1]
        self.stats['neighbor_cache_misses'] += 1

        # Exact-topology frozen FIT retrieval with automatic domain-level fallback.
        pool = self.fit_by_topology.get(key)
        if not pool:
            pool = [row for row in self.fit_by_domain.get(key[0], ())
                    if len(row['stages']) >= meta['stages']]
            if pool:
                self.stats['domain_fallback_retrievals'] += 1
        if not pool:
            return []
        current_log = math.log1p(
            sum(current.values()) * widths[stage] / max(1, len(current)))

        def distance(row):
            fs = self._feature(row)
            score = abs(fs[stage][0] - current_log)
            score += .35 * sum(abs(a - b[2])
                               for a, b in zip(widths, fs))
            for sid, members in observed.items():
                if sid < stage and sid < len(fs):
                    inputs = sum(x['declared_input']
                                 for x in members.values())
                    outputs = max((x['output'] for x in members.values()),
                                  default=0)
                    score += .5 * abs(math.log1p(inputs) - fs[sid][0])
                    score += .5 * abs(math.log1p(outputs) - fs[sid][1])
            return score, str(row['id'])

        result = sorted(pool, key=distance)[:self.k]
        meta['neighbor_cache'][stage] = (signature, result)
        return result

    @staticmethod
    def member_target(row, stage, member, width, cap):
        outputs = row['stages'][stage]['outputs']
        if not outputs:
            return 0
        index = min(len(outputs) - 1,
                    member * len(outputs) // max(1, width))
        return min(cap, outputs[index])

    def future_components(self, row, stage, widths, cap, stage_caps=()):
        key = (row['id'], stage, tuple(widths), cap, stage_caps)
        if key in self.future_cache:
            self.stats['future_cache_hits'] += 1
            self.future_cache.move_to_end(key)
            return self.future_cache[key]
        self.stats['future_cache_misses'] += 1
        work = critical = credit = 0.
        for sid in range(stage + 1, len(widths)):
            donor_stage = row['stages'][sid]
            stage_cap = stage_caps[sid] if stage_caps else cap
            outputs = [min(stage_cap, value)
                       for value in donor_stage['outputs']]
            ratio = widths[sid] / max(1, len(outputs))
            inputs = donor_stage['inputs']
            if self.kv_bw_crossover is not None:
                l0 = self.kv_bw_crossover
                decode_work = 0.0
                for idx, out in enumerate(outputs):
                    inp = inputs[min(idx, len(inputs) - 1)] if inputs else 0.0
                    decode_work += out * (1.0 + (inp + 0.5 * out) / l0)
                work += (decode_work + sum(inputs) / self.prefill_unit) * ratio
            else:
                work += (sum(outputs) + sum(inputs) / self.prefill_unit) * ratio
            critical += (max(outputs, default=0.) +
                         max(donor_stage['inputs'], default=0.) /
                         self.prefill_unit + self.gap_units)
            credit += (sum(donor_stage['inputs']) +
                       8 * sum(outputs)) * ratio
        result = (work, critical, credit)
        self.future_cache[key] = result
        if len(self.future_cache) > self.future_cache_capacity:
            self.future_cache.popitem(last=False)
        return result

    @staticmethod
    def zero(reason, missing=0, supported=False, slack=0.0, expired=False,
             topology=None, fit_donors=0):
        return {
            'supported': supported, 'probability': 0.,
            'remaining_work': None, 'critical_mean_seconds': None,
            'critical_median_seconds': None, 'critical_min_seconds': None,
            'slack_seconds': float(slack), 'expired': bool(expired),
            'current_remaining_tokens': None, 'score': 0.,
            'expected_credited_tokens': 0., 'mean_chain_tokens': None,
            'donors': 0, 'fit_donors': fit_donors, 'topology': topology,
            'survival_backoff': False,
            'estimated_unsubmitted_members': missing, 'reason': reason,
        }

    def estimate(self, meta, stage, views, slack, token_seconds):
        start = time.perf_counter()
        self.stats['estimate_calls'] += 1
        try:
            return self._estimate(meta, stage, views, slack, token_seconds)
        finally:
            self.stats['estimate_seconds'] += time.perf_counter() - start

    def _compute_trajectory_arrays(self, meta, stage, views, donors, missing):
        width = meta['widths'][stage]
        cap = meta.get('future_max_tokens', 1024)
        stage_caps = meta.get('generation_caps', ())
        survivors = [row for row in donors
                     if all(self.member_target(row, stage, view['member'],
                                               width, view['max_tokens']) >
                            view['generated'] for view in views)]
        # Condition strictly on surviving donors whenever >=1 survivor exists;
        # only fall back to the full neighborhood with a guarded residual floor
        # when current progress exceeds every retrieved donor (0 survivors).
        survival_backoff = not survivors
        selected = donors if survival_backoff else survivors
        prefix_credit = sum(
            z['declared_input'] + 8 * z['output']
            for members in meta['observed'].values()
            for z in members.values())
        work, critical_units, current, credits = [], [], [], []
        for row in selected:
            remaining = [max(0., self.member_target(
                row, stage, view['member'], width, view['max_tokens']) -
                view['generated']) for view in views]
            if survival_backoff:
                remaining = [min(max(0, view['max_tokens'] - view['generated']),
                                 max(25., value))
                             for view, value in zip(views, remaining)]
            prefill = [view['prefill_tokens'] for view in views]
            kv_lengths = [
                view.get('prompt', view['declared_input']) + view['generated'] + 0.5 * value
                for view, value in zip(views, remaining)
            ]
            credit = prefix_credit + sum(
                view.get('prompt', view['declared_input']) +
                8 * (view['generated'] + value)
                for view, value in zip(views, remaining))
            for member in missing:
                donor_stage = row['stages'][stage]
                outputs = donor_stage['outputs']
                if not outputs:
                    continue
                index = min(len(outputs) - 1,
                            member * len(outputs) // max(1, width))
                value = min(stage_caps[stage] if stage_caps else cap, outputs[index])
                inputs = donor_stage['inputs']
                inp = inputs[min(index, len(inputs) - 1)] if inputs else 0
                remaining.append(value)
                prefill.append(inp)
                kv_lengths.append(inp + 0.5 * value)
                credit += inp + 8 * value
            if self.kv_bw_crossover is not None:
                l0 = self.kv_bw_crossover
                decode_work = sum(
                    rem * (1.0 + avg_kv / l0)
                    for rem, avg_kv in zip(remaining, kv_lengths)
                )
            else:
                decode_work = sum(remaining)
            work_now = decode_work + sum(prefill) / self.prefill_unit
            critical_now = (max(remaining, default=0.) +
                            max(prefill, default=0.) / self.prefill_unit)
            current.append(max(remaining, default=0.))
            future_work, future_critical, future_credit = \
                self.future_components(row, stage, meta['widths'], cap, stage_caps)
            work.append(work_now + (future_work if self.include_future_work else 0.0))
            critical_units.append(
                self.factor * (critical_now + (future_critical if self.include_future_critical else 0.0)) +
                self.guard_units)
            credits.append(credit + (future_credit if self.include_future_credit else 0.0))
        mean_work = max(1., sum(work) / len(work))
        return (
            tuple(critical_units),
            tuple(credits),
            mean_work,
            sum(current) / len(current),
            sum(credits) / len(credits),
            len(selected),
            survival_backoff,
        )

    def _estimate(self, meta, stage, views, slack, token_seconds):
        key = topology_key(meta)
        fit_donors = self.fit_counts.get(key, 0)
        width = meta['widths'][stage]
        live = {view['member'] for view in views}
        done = meta['observed'].get(stage, {})
        missing = [i for i in range(width)
                   if i not in live and i not in done]
        if slack <= 0:
            self.stats['expired_short_circuits'] += 1
            return self.zero('whole_chain_deadline_expired',
                             len(missing), supported=True,
                             slack=slack, expired=True,
                             topology=key, fit_donors=fit_donors)
        donors = self.neighbors(meta, stage, views)
        if not donors:
            return self.zero('no_fit_donor', len(missing),
                             slack=slack, expired=False,
                             topology=key, fit_donors=fit_donors)

        # Immutable frozen FIT bank means static waiting evaluations stay cached indefinitely.
        static_waiting = bool(views) and all(
            v['generated'] == 0 for v in views)
        static_key = None
        if static_waiting:
            observed_sig = tuple(
                (sid, tuple((i, z['declared_input'], z['output'])
                            for i, z in sorted(members.items())))
                for sid, members in sorted(meta['observed'].items()))
            static_key = (
                key, stage, meta.get('future_max_tokens', 1024), meta.get('generation_caps', ()),
                tuple((v['member'], v['declared_input'],
                       v.get('prompt', v['declared_input']),
                       v['prefill_tokens'], v['max_tokens'])
                      for v in sorted(views, key=lambda item: item['member'])),
                observed_sig)
            cached = self.static_eval_cache.get(static_key)
        else:
            cached = None

        if cached is not None:
            self.stats['static_eval_hits'] += 1
            self.static_eval_cache.move_to_end(static_key)
            (critical_units, credits, mean_work, mean_current,
             mean_chain_tokens, donor_count, survival_backoff) = cached
        else:
            self.stats['static_eval_misses'] += 1
            arrays = self._compute_trajectory_arrays(
                meta, stage, views, donors, missing)
            (critical_units, credits, mean_work, mean_current,
             mean_chain_tokens, donor_count, survival_backoff) = arrays
            if static_key is not None:
                self.static_eval_cache[static_key] = arrays
                if len(self.static_eval_cache) > self.static_cache_capacity:
                    self.static_eval_cache.popitem(last=False)

        critical = [u * token_seconds for u in critical_units]
        n = len(critical)
        ordered_critical = sorted(critical)
        timely_credit = 0.0
        timely_count = 0
        for val, cred in zip(critical, credits):
            if val <= slack:
                timely_count += 1
                timely_credit += cred
        probability = timely_count / n
        expected_credit = timely_credit / n
        return {
            'supported': True, 'probability': probability,
            'remaining_work': mean_work,
            'critical_mean_seconds': sum(critical) / n,
            'critical_median_seconds': ordered_critical[(n - 1) // 2],
            'critical_min_seconds': ordered_critical[0],
            'slack_seconds': float(slack),
            'expired': False,
            'current_remaining_tokens': mean_current,
            'score': expected_credit / mean_work,
            'expected_credited_tokens': expected_credit,
            'mean_chain_tokens': mean_chain_tokens,
            'donors': donor_count, 'fit_donors': fit_donors,
            'topology': key, 'survival_backoff': survival_backoff,
            'estimated_unsubmitted_members': len(missing),
        }
