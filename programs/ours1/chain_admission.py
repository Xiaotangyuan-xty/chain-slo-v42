"""D2 working-set admission: bounded residency protection P_t, short-horizon KV, and Cohort."""
import math


def blocks(member, block_size=16, horizon=50):
    future = min(member['max_tokens'], member['generated'] + horizon)
    return math.ceil((member['prompt'] + future) / block_size)


def _row(goal, chosen, need, admit_tier='rejected'):
    return {
        'chain': goal['chain'], 'stage': goal['stage'],
        'deadline': goal['deadline'], 'probability': goal['probability'],
        'remaining_work': goal.get('remaining_work'),
        'critical_mean_seconds': goal.get('critical_mean_seconds'),
        'critical_median_seconds': goal.get('critical_median_seconds'),
        'critical_min_seconds': goal.get('critical_min_seconds'),
        'slack_seconds': goal.get('slack_seconds'),
        'admit_tier': admit_tier,
        'score': goal['score'],
        'expected_credited_tokens': goal.get('expected_credited_tokens', 0.),
        'donors': goal.get('donors', 0),
        'fit_donors': goal.get('fit_donors', 0),
        'topology': goal.get('topology'),
        'reservation_blocks': need,
        'members': [member['request'] for member in goal['members']],
        'selected': [member['request'] for member in chosen],
    }


def select(goals, capacity, max_seqs, block_size=16, *,
           incumbent_chains=None, incumbent_factor=1.0,
           continued_chains=None, continued_incumbent_factor=None,
           protected_requests=None, use_kv_budget=True, use_cohort=True,
           reservation_horizon=50, allow_first_member_overbudget=True,
           stage0_capacity=None, stage0_min_probability=0.0):
    charges = {member['request']: blocks(member, block_size, horizon=reservation_horizon)
               for goal in goals for member in goal['members']}

    def fits_kv(delta, *, stage=1):
        if not use_kv_budget:
            return True
        limit = capacity
        if stage == 0 and stage0_capacity is not None:
            limit = min(capacity, stage0_capacity)
        return used + delta <= limit

    # Seed working set with bounded hard residency protection P_t (Q tokens).
    protected_set = set(protected_requests or ())
    selected = set()
    used = 0
    for goal in goals:
        for member in goal['members']:
            rid = member['request']
            if rid in protected_set and rid not in selected:
                selected.add(rid)
                used += charges[rid]
    protected_in_goals = bool(selected)

    incumbent_set = set(incumbent_chains or ())
    continued_set = set(continued_chains or ())
    factor = max(1.0, float(incumbent_factor))
    cont_factor = (max(factor, float(continued_incumbent_factor))
                   if continued_incumbent_factor is not None else factor)

    def chain_boost(cid):
        if cid in continued_set:
            return cont_factor
        if cid in incumbent_set:
            return factor
        return 1.0

    def is_feasible(goal):
        if goal.get('stage', 0) == 0 and stage0_min_probability > 0.0:
            return goal['probability'] >= stage0_min_probability
        return goal['probability'] > 0

    positive = [goal for goal in goals
                if is_feasible(goal) and
                not goal.get('expired', False) and
                goal.get('slack_seconds', 1.0) > 0]
    ordered = sorted(positive, key=lambda goal: (
        -(goal['score'] * chain_boost(goal['chain'])),
        goal['deadline'], goal['arrival']))

    rows = {}
    for goal in ordered:
        stage = goal.get('stage', 0)
        strict_stage0 = stage == 0 and stage0_capacity is not None
        members = sorted(goal['members'], key=lambda member: member['arrival'])
        need = sum(charges[member['request']] for member in members)
        chosen = [member for member in members
                  if member['request'] in selected]
        had_protected = bool(chosen)
        pending = [member for member in members
                   if member['request'] not in selected]
        incremental = sum(charges[member['request']] for member in pending)
        added = []
        if use_cohort:
            if (fits_kv(incremental, stage=stage) and
                    len(selected) + len(pending) <= max_seqs):
                added = list(pending)
                used += incremental
            elif not selected and not strict_stage0:
                # First-member packing exception prevents head-of-line deadlock.
                for member in pending:
                    charge = charges[member['request']]
                    if ((not added or fits_kv(charge, stage=stage)) and
                            len(added) < max_seqs):
                        added.append(member)
                        used += charge
        else:
            for member in pending:
                charge = charges[member['request']]
                cur_sel = len(selected) + len(added)
                first = (
                    allow_first_member_overbudget and not strict_stage0
                    and not selected and not added
                )
                if (first or fits_kv(charge, stage=stage)) and cur_sel < max_seqs:
                    added.append(member)
                    used += charge
        chosen += added
        selected.update(member['request'] for member in added)
        if added:
            tier = 'positive'
        elif had_protected:
            tier = 'protected'
        else:
            tier = 'rejected'
        rows[goal['chain']] = _row(goal, chosen, need, admit_tier=tier)

    for goal in goals:
        if goal['chain'] in rows:
            continue
        members = goal['members']
        need = sum(charges[member['request']] for member in members)
        chosen = [member for member in members if member['request'] in selected]
        tier = 'protected' if chosen else 'rejected'
        rows[goal['chain']] = _row(goal, chosen, need, admit_tier=tier)

    if not positive and not protected_in_goals:
        if not goals:
            return set(), []
        # Fall back to native scheduling ONLY when at least one live chain
        # lacks FIT support (no_fit_donor).
        if any(not goal.get('supported', True) for goal in goals):
            return None, [rows[goal['chain']] for goal in goals]
        # All live chains are FIT-supported yet predicted probability == 0:
        # never bypass working-set filtering to admit all live chains. At most
        # one closest-to-feasible unexpired chain may be admitted under normal
        # KV/Cohort/max_seqs bounds so an idle GPU does not busy-spin while
        # preventing multi-slot late-work flooding.
        unexpired = [
            goal for goal in goals
            if not goal.get('expired', False) and
            goal.get('slack_seconds', 0.0) > 0
        ]
        if unexpired:
            best = min(
                unexpired,
                key=lambda goal: (
                    (float(goal['critical_min_seconds'])
                     if goal.get('critical_min_seconds') is not None
                     else float('inf')) - float(goal.get('slack_seconds', 0.0)),
                    goal['deadline'],
                    goal['arrival'],
                ),
            )
            members = sorted(best['members'],
                             key=lambda member: member['arrival'])
            need = sum(charges[member['request']] for member in members)
            stage = best.get('stage', 0)
            strict_stage0 = stage == 0 and stage0_capacity is not None
            added = []
            if use_cohort:
                if fits_kv(need, stage=stage) and len(members) <= max_seqs:
                    added = list(members)
                    used += need
                elif not strict_stage0:
                    for member in members:
                        charge = charges[member['request']]
                        if (fits_kv(charge, stage=stage) and
                                len(added) < max_seqs):
                            added.append(member)
                            used += charge
            else:
                for member in members:
                    charge = charges[member['request']]
                    first = (
                        allow_first_member_overbudget
                        and not strict_stage0
                        and not added
                    )
                    if ((first or fits_kv(charge, stage=stage)) and
                            len(added) < max_seqs):
                        added.append(member)
                        used += charge
            selected.update(member['request'] for member in added)
            rows[best['chain']] = _row(
                best, added, need,
                admit_tier=('best_effort_single' if added else 'rejected'))
        return selected, [rows[goal['chain']] for goal in goals]
    return selected, [rows[goal['chain']] for goal in goals]
