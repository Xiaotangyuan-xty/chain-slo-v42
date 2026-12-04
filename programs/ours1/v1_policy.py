"""Backend-independent chain admission state for the vLLM V1 port."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
import time

from .chain_admission import blocks, select


def _index(value):
    return type(value) is int and value >= 0


@dataclass(frozen=True)
class Member:
    chain_id: str
    domain: str
    widths: tuple[int, ...]
    stage: int
    member: int
    deadline_unix_s: float
    generation_caps: tuple[int, ...] = ()

    @classmethod
    def parse(cls, value):
        """Accept a Python mapping or a JSON string in OpenAI vllm_xargs."""
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError) as exc:
                raise ValueError("ours1 metadata must be a JSON object") from exc
        if not isinstance(value, dict):
            raise ValueError("ours1 metadata must be an object")
        chain_id = value.get("chain_id")
        domain = value.get("domain")
        widths = value.get("stage_widths")
        stage = value.get("stage")
        member = value.get("member")
        deadline = value.get("deadline_unix_s")
        caps = value.get("generation_caps", ())
        if not isinstance(chain_id, str) or not 0 < len(chain_id) <= 256:
            raise ValueError("chain_id must be a nonempty string")
        if not isinstance(domain, str) or not 0 < len(domain) <= 128:
            raise ValueError("domain must be a nonempty string")
        if not isinstance(widths, (list, tuple)) or not 1 <= len(widths) <= 32 or any(
            not _index(w) or not 1 <= w <= 1024 for w in widths
        ):
            raise ValueError("stage_widths must contain positive integers")
        if not _index(stage) or stage >= len(widths):
            raise ValueError("stage is outside the declared topology")
        if not _index(member) or member >= widths[stage]:
            raise ValueError("member is outside its stage")
        if type(deadline) not in (int, float) or not 0 < deadline < 1e11:
            raise ValueError("deadline_unix_s must be a finite Unix timestamp")
        if not isinstance(caps, (list, tuple)) or (
            caps and (len(caps) != len(widths) or any(
                not _index(cap) or cap == 0 for cap in caps
            ))
        ):
            raise ValueError("generation_caps must contain one positive cap per stage")
        return cls(chain_id, domain, tuple(widths), stage, member, float(deadline), tuple(caps))


@dataclass
class _Chain:
    contract: Member
    deadline: float
    observed: dict = field(default_factory=dict)
    active: dict = field(default_factory=dict)
    neighbor_cache: dict = field(default_factory=dict)
    failed: bool = False
    admitted_score: float | None = None
    handoff: tuple[int, float] | None = None


@dataclass(frozen=True)
class RequestView:
    request_id: str
    prompt: int
    generated: int
    computed: int
    max_tokens: int
    arrival: float

    def forecast_view(self, member, cap):
        prefill = max(0, self.prompt + self.generated - self.computed)
        if self.computed >= self.prompt:
            prefill = 0
        return dict(
            request=self.request_id, member=member, declared_input=self.prompt,
            prompt=self.prompt, generated=self.generated, prefill_tokens=prefill,
            max_tokens=cap, arrival=self.arrival,
        )


@dataclass(frozen=True)
class Plan:
    visible: tuple[str, ...]
    refresh_at: float = math.inf
    kv_deferred: bool = False
    admitted_scores: dict[str, float] = field(default_factory=dict)
    fast_track: tuple[str, ...] = ()
    handoff_reserved: int = 0
    standby_refill: tuple[str, ...] = ()
    prefix_visible: tuple[str, ...] = ()
    remaining_slots: int = 0
    remaining_free_blocks: int = 0
    blocked_cohorts: bool = False
    replaced_ready_floor: float = 0.0
    fit_ran: bool = False
    standby_filtered: bool = False


@dataclass(frozen=True)
class _Standby:
    chain_id: str
    stage: int
    members: tuple[str, ...]
    score: float
    minimum: float | None
    token_seconds: float


@dataclass(frozen=True)
class Displacement:
    victims: tuple[str, ...]
    replacement: tuple[str, ...]
    replacement_score: float
    effective_score: float
    victim_floor: float


class WorkflowPlanner:
    """Rank complete waiting cohorts and fast-track admitted successors."""

    def __init__(self, forecaster, handoff_seconds=0.12, prune_grace_seconds=3600.0):
        self.forecaster = forecaster
        self.handoff_seconds = handoff_seconds
        self.prune_grace_seconds = prune_grace_seconds
        self.chains = {}
        self.bindings = {}
        self.epoch = 0
        self.standby = ()

    def register(self, request_id, member, *, now, wall_now):
        if request_id in self.bindings:
            raise ValueError("duplicate workflow request ID")
        self._prune(now)
        chain = self.chains.get(member.chain_id)
        if chain is None:
            if member.stage != 0:
                if member.deadline_unix_s <= wall_now:
                    # An already-expired chain whose prior state was pruned must
                    # stay bound as late rather than falling back to ordinary traffic.
                    chain = _Chain(member, now + (member.deadline_unix_s - wall_now))
                    chain.active[(member.stage, member.member)] = request_id
                    self.chains[member.chain_id] = chain
                    self.bindings[request_id] = (member, chain)
                    self.epoch += 1
                    return
                raise ValueError("chain did not start at stage 0")
            chain = _Chain(member, now + (member.deadline_unix_s - wall_now))
        spec = chain.contract
        if (
            member.domain, member.widths, member.deadline_unix_s, member.generation_caps
        ) != (spec.domain, spec.widths, spec.deadline_unix_s, spec.generation_caps):
            raise ValueError("inconsistent metadata in one chain")
        if chain.failed:
            raise ValueError("cannot continue an aborted chain")
        if chain.deadline > now and any(
            len(chain.observed.get(i, ())) != member.widths[i] for i in range(member.stage)
        ):
            raise ValueError("request arrived before the previous stage completed")
        slot = (member.stage, member.member)
        if slot in chain.active or member.member in chain.observed.get(member.stage, ()):
            raise ValueError("duplicate member in one stage")
        chain.active[slot] = request_id
        self.chains[member.chain_id] = chain
        self.bindings[request_id] = (member, chain)
        self.epoch += 1

    def record_dispatch(self, request_id, score):
        entry = self.bindings.get(request_id)
        if entry is not None:
            member, chain = entry
            if score is not None:
                chain.admitted_score = score
            if chain.handoff is not None and chain.handoff[0] == member.stage:
                chain.handoff = None
                self.epoch += 1

    def finish(self, request_id, *, succeeded, prompt, generated, now=None):
        entry = self.bindings.pop(request_id, None)
        if entry is None:
            return
        member, chain = entry
        chain.active.pop((member.stage, member.member))
        if succeeded:
            chain.observed.setdefault(member.stage, {})[member.member] = {
                "declared_input": prompt, "output": generated,
            }
        else:
            chain.failed = True
            chain.handoff = None
            chain.admitted_score = None
        last = len(member.widths) - 1
        complete = len(chain.observed.get(last, ())) == member.widths[last]
        stamp = time.monotonic() if now is None else now
        if chain.deadline <= stamp:
            chain.handoff = None
            chain.admitted_score = None
        elif (
            succeeded and not chain.failed and member.stage < last
            and len(chain.observed[member.stage]) == member.widths[member.stage]
            and chain.admitted_score is not None and self.handoff_seconds > 0
        ):
            chain.handoff = (member.stage + 1, min(chain.deadline, stamp + self.handoff_seconds))
        if not chain.active and (chain.failed or complete):
            self.chains.pop(member.chain_id, None)
        self.epoch += 1

    def _prune(self, now):
        for chain_id, chain in list(self.chains.items()):
            if not chain.active and chain.deadline + self.prune_grace_seconds <= now:
                del self.chains[chain_id]

    def has_ready_workflow(self, waiting, running, now):
        """Cheap check for whether any complete unexpired waiting cohort exists."""
        waiting_by_chain, running_by_chain = defaultdict(int), defaultdict(int)
        for r in waiting:
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                member, chain = entry
                if not chain.failed and chain.deadline > now:
                    waiting_by_chain[(member.chain_id, member.stage)] += 1
        if not waiting_by_chain:
            return False
        for r in running:
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                member, _ = entry
                running_by_chain[(member.chain_id, member.stage)] += 1
        for (cid, stage), count in waiting_by_chain.items():
            chain = self.chains.get(cid)
            if chain is None:
                continue
            if (
                count + running_by_chain[(cid, stage)] + len(chain.observed.get(stage, ()))
                == chain.contract.widths[stage]
            ):
                return True
        return False

    def lookahead_blocks(self, r, block_size):
        entry = self.bindings.get(r.request_id)
        if entry:
            member, _ = entry
            cap = member.generation_caps[member.stage] if member.generation_caps else r.max_tokens
        else:
            cap = r.max_tokens
        return blocks(dict(prompt=r.prompt, generated=r.generated, max_tokens=cap), block_size)

    def _estimate_goal(self, cid, member, chain, requests, now, token_seconds):
        meta = dict(
            chain_domain=member.domain, stages=len(member.widths),
            widths=member.widths, observed=chain.observed,
            neighbor_cache=chain.neighbor_cache, generation_caps=member.generation_caps,
        )
        views = [
            r.forecast_view(self.bindings[r.request_id][0].member,
                            member.generation_caps[member.stage]
                            if member.generation_caps else r.max_tokens)
            for r in requests
        ]
        estimate = self.forecaster.estimate(
            meta, member.stage, views, chain.deadline - now, token_seconds
        )
        return dict(**estimate, chain=cid, stage=member.stage, deadline=chain.deadline,
                    arrival=min(r.arrival for r in requests), members=views)

    def propose_displacement(self, waiting, running, *, native_blocks, free_blocks,
                             block_size, now, token_seconds, slots=0, maximum=3,
                             skip_waiting=(), min_replacement_score=0.0):
        """Compare complete cohorts only; native re-prefill is a real cost."""
        if not waiting or not running:
            return None
        skip_ids = set(skip_waiting)
        pending, active = defaultdict(list), defaultdict(list)
        for r in waiting:
            if r.request_id in skip_ids:
                continue
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                pending[entry[0].chain_id].append(r)
        if not pending:
            return None
        for r in running:
            entry = self.bindings.get(r.request_id)
            if entry:
                active[entry[0].chain_id].append(r)

        victims = []
        for cid, requests in active.items():
            if cid in pending or len(requests) > maximum:
                continue  # Do not evict part of an in-flight Cohort.
            member, chain = self.bindings[requests[0].request_id]
            if not chain.failed and (
                len(requests) + len(chain.observed.get(member.stage, ())) != member.widths[member.stage]
            ):
                continue
            expired_or_failed = chain.failed or chain.deadline <= now
            if expired_or_failed:
                floor = 0.0
                recompute = 0.0
            else:
                goal = self._estimate_goal(cid, member, chain, requests, now, token_seconds)
                if not goal.get("supported", True):
                    continue
                if goal["probability"] > 0 and 0 < (goal.get("current_remaining_tokens") or 0) <= 16:
                    continue  # Finishing a useful near-complete stage is cheaper.
                if goal["probability"] == 0:
                    floor = 0.0
                    recompute = 0.0
                else:
                    floor = goal["score"] * (2.0 if member.stage > 0 else 1.5)
                    # Prefill units are the same units used in the D1 work denominator.
                    recompute = sum(r.prompt + r.generated for r in requests) / self.forecaster.prefill_unit
            returned = sum(max(native_blocks[r.request_id], self.lookahead_blocks(r, block_size))
                           for r in requests)
            victims.append((floor, recompute, cid, requests, returned))
        if not victims:
            return None
        victims.sort(key=lambda row: row[:3])

        best = None
        for cid, siblings in pending.items():
            if cid in active or len(siblings) > maximum:
                continue
            member, chain = self.bindings[siblings[0].request_id]
            if (chain.failed or chain.deadline <= now or
                len(siblings) + len(chain.observed.get(member.stage, ())) != member.widths[member.stage]):
                continue
            needed = sum(self.lookahead_blocks(r, block_size) for r in siblings)
            need_slots = max(0, len(siblings) - slots)
            if need_slots == 0 and needed <= free_blocks:
                continue  # Already fits without preemption.
            goal = self._estimate_goal(cid, member, chain, siblings, now, token_seconds)
            if not goal["probability"] or not goal.get("remaining_work"):
                continue
            rep_boost = 2.0 if member.stage > 0 else 1.0
            picked, cost, freed, floor = [], 0.0, free_blocks, 0.0
            for price, extra, _, cohort, returned in victims:
                if len(picked) + len(cohort) > maximum:
                    continue
                picked.extend(r.request_id for r in cohort)
                cost += extra
                freed += returned
                floor = max(floor, price)
                if len(picked) >= need_slots and freed >= needed:
                    adjusted = (goal["expected_credited_tokens"] / (goal["remaining_work"] + cost)) * rep_boost
                    threshold = max(floor, min_replacement_score)
                    if adjusted > threshold and (
                        best is None or adjusted - threshold > best.effective_score - best.victim_floor
                    ):
                        best = Displacement(tuple(picked), tuple(r.request_id for r in siblings),
                                            goal["score"], adjusted, threshold)
                    break
        return best

    def plan(self, waiting, running, *, slots, free_blocks, block_size, now, token_seconds,
             reuse_standby=False, allow_fit=True):
        self._prune(now)
        ordinary, late = [], []
        waiting_by_chain, running_by_chain = defaultdict(list), defaultdict(list)
        refresh_at = math.inf
        for r in waiting:
            entry = self.bindings.get(r.request_id)
            if entry is None:
                ordinary.append(r)
            else:
                member, chain = entry
                if chain.failed or chain.deadline <= now:
                    late.append(r)
                else:
                    refresh_at = min(refresh_at, chain.deadline)
                    waiting_by_chain[member.chain_id].append(r)
        has_live_running = False
        for r in running:
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                running_by_chain[entry[0].chain_id].append(r)
                if not entry[1].failed and entry[1].deadline > now:
                    has_live_running = True
                    refresh_at = min(refresh_at, entry[1].deadline)

        handoffs = {
            cid: chain for cid, chain in self.chains.items()
            if not chain.failed and chain.deadline > now
            and chain.handoff is not None and chain.handoff[1] > now
        }
        if handoffs:
            refresh_at = min(refresh_at, min(chain.handoff[1] for chain in handoffs.values()))

        if not waiting_by_chain:
            self.standby = ()
            if not handoffs and not has_live_running:
                # True drain: no unexpired workflow anywhere in the system.
                return Plan(tuple(r.request_id for r in waiting), refresh_at)
            visible = [r.request_id for r in ordinary]
            rem_slots = max(0, slots - len(ordinary))
            held = sum(
                min(chain.contract.widths[chain.handoff[0] - 1], chain.contract.widths[chain.handoff[0]])
                for chain in handoffs.values()
            )
            reserved = min(held, rem_slots)
            return Plan(tuple(visible), refresh_at, handoff_reserved=reserved,
                        prefix_visible=tuple(visible),
                        remaining_slots=max(0, rem_slots - reserved))

        visible = [r.request_id for r in ordinary]
        slots = max(0, slots - len(ordinary))
        free_blocks = max(0, free_blocks - sum(
            self.lookahead_blocks(r, block_size) for r in ordinary
        ))
        ready, continuations = [], []
        kv_deferred = False
        for cid, siblings in waiting_by_chain.items():
            member, chain = self.bindings[siblings[0].request_id]
            stage = member.stage
            active = running_by_chain[cid]
            if len(siblings) + len(active) + len(chain.observed.get(stage, ())) != member.widths[stage]:
                continue  # A partial submission must not break cohort admission.
            siblings.sort(key=lambda r: self.bindings[r.request_id][0].member)
            need = sum(self.lookahead_blocks(r, block_size) for r in siblings)
            if active:
                continuations.append((chain.deadline, cid, siblings, need))
            else:
                ready.append((cid, member, chain, siblings, need))

        for _, _, siblings, need in sorted(continuations, key=lambda item: item[:2]):
            if len(siblings) <= slots and need <= free_blocks:
                visible.extend(r.request_id for r in siblings)
                slots -= len(siblings)
                free_blocks -= need
            elif len(siblings) <= slots:
                kv_deferred = True

        # O(1) fast-track continuation for any already-admitted chain's successor stage,
        # decoupled from the 120ms empty-slot handoff reservation TTL.
        fast_track = []
        scores = {}
        eligible = sorted(
            (r for r in ready if r[1].stage > 0 and r[2].admitted_score is not None),
            key=lambda r: (-r[2].admitted_score, r[2].deadline, r[0]),
        )
        taken = set()
        for cid, _, chain, siblings, need in eligible:
            if len(siblings) <= slots and need <= free_blocks:
                ids = [r.request_id for r in siblings]
                visible.extend(ids)
                fast_track.extend(ids)
                scores.update(dict.fromkeys(ids, chain.admitted_score))
                slots -= len(ids)
                free_blocks -= need
                taken.add(cid)
            elif len(siblings) <= slots:
                kv_deferred = True
        if taken:
            ready = [r for r in ready if r[0] not in taken]

        held = 0
        for cid, chain in handoffs.items():
            if cid in taken:
                continue
            stage = chain.handoff[0]
            widths = chain.contract.widths
            held += min(widths[stage - 1], widths[stage])
        reserved = min(held, slots)
        slots -= reserved

        prefix_visible = tuple(visible)
        pre_ready_slots = slots
        pre_ready_free = free_blocks

        refill = []
        replaced_ready_scores = []
        blocked_cohorts = False
        if reuse_standby and slots and self.standby:
            by_chain = {r[0]: r for r in ready}
            promoted = set()
            remaining_standby = []
            for previous in self.standby:
                candidate = by_chain.get(previous.chain_id)
                if candidate is None:
                    continue
                _, member, chain, siblings, need = candidate
                if chain.failed or chain.deadline <= now or member.stage != previous.stage:
                    continue
                ids = tuple(r.request_id for r in siblings)
                if ids != previous.members:
                    continue
                if previous.minimum is not None and (
                    previous.minimum * token_seconds / previous.token_seconds > chain.deadline - now
                ):
                    continue
                if not slots or len(ids) > slots:
                    remaining_standby.append(previous)
                    if len(ids) > slots:
                        blocked_cohorts = True
                    continue
                if need > free_blocks:
                    kv_deferred = True
                    blocked_cohorts = True
                    remaining_standby.append(previous)
                    continue
                visible.extend(ids)
                refill.extend(ids)
                scores.update(dict.fromkeys(ids, previous.score))
                replaced_ready_scores.append(previous.score * (2.0 if previous.stage > 0 else 1.0))
                promoted.add(previous.chain_id)
                slots -= len(ids)
                free_blocks -= need
            self.standby = tuple(remaining_standby)
            if promoted:
                ready = [r for r in ready if r[0] not in promoted]

        fit_ran = False
        standby_filtered = False
        if slots == 0 or not allow_fit:
            if ready:
                blocked_cohorts = True
        else:
            fit_ran = True
            all_goals = []
            fit_goals = []
            blocked_goals = []
            for cid, member, chain, siblings, need in ready:
                goal = self._estimate_goal(cid, member, chain, siblings, now, token_seconds)
                all_goals.append(goal)
                if goal["probability"] == 0 and goal.get("supported", True):
                    chain.admitted_score = None
                if len(siblings) <= slots and need <= free_blocks:
                    fit_goals.append(goal)
                else:
                    if len(siblings) <= slots and need > free_blocks:
                        kv_deferred = True
                    if goal["probability"] > 0:
                        blocked_cohorts = True
                    blocked_goals.append(goal)

            continued = {goal["chain"] for goal in all_goals if goal["stage"] > 0}
            fit_goals.sort(key=lambda g: (
                -g["score"] * (2.0 if g["chain"] in continued else 1.0),
                g["deadline"], g["arrival"], g["chain"],
            ))
            chosen, decisions = select(
                fit_goals, free_blocks, slots, block_size,
                continued_chains=continued, continued_incumbent_factor=2.0,
            )
            if chosen is None:
                # No usable FIT donor: expose only whole cohorts, in arrival order.
                for g in sorted(fit_goals, key=lambda goal: goal["arrival"]):
                    views = g["members"]
                    need = sum(blocks(v, block_size) for v in views)
                    if len(views) <= slots and need <= free_blocks:
                        visible.extend(v["request"] for v in views)
                        slots -= len(views)
                        free_blocks -= need
            else:
                spent = 0
                for row in decisions:
                    if not row["selected"]:
                        continue
                    if row["admit_tier"] == "best_effort_single" and (running or visible):
                        continue
                    visible.extend(row["selected"])
                    slots -= len(row["selected"])
                    spent += row["reservation_blocks"]
                    if row["probability"] > 0:
                        scores.update(dict.fromkeys(row["selected"], row["score"]))
                        replaced_ready_scores.append(
                            row["score"] * (2.0 if row["stage"] > 0 else 1.0)
                        )
                free_blocks = max(0, free_blocks - spent)
                for row in decisions:
                    if row["probability"] > 0 and not row["selected"]:
                        blocked_cohorts = True
                        if len(row["members"]) <= slots and row["reservation_blocks"] > free_blocks:
                            kv_deferred = True

            # Build standby strictly from UNSELECTED positive cohorts (including wider cohorts).
            admitted_st0 = [
                r["score"] for r in decisions
                if r["stage"] == 0 and r["selected"] and r["probability"] > 0
                and r["admit_tier"] != "best_effort_single"
            ]
            floor = 0.85 * min(admitted_st0, default=0.0)
            unselected = []
            for row in decisions:
                if row["probability"] > 0 and not row["selected"]:
                    unselected.append((
                        row["chain"], row["stage"], tuple(row["members"]),
                        row["score"], row["critical_min_seconds"], row["deadline"],
                    ))
            for g in blocked_goals:
                if g["probability"] > 0:
                    unselected.append((
                        g["chain"], g["stage"], tuple(v["request"] for v in g["members"]),
                        g["score"], g.get("critical_min_seconds"), g["deadline"],
                    ))
            unselected.sort(key=lambda item: (
                -item[3] * (2.0 if item[1] > 0 else 1.0), item[5], item[0],
            ))
            new_standby = []
            for cid, stage, members, score, cmin, _ in unselected:
                if stage == 0 and floor > 0.0 and score < floor:
                    standby_filtered = True
                    continue
                new_standby.append(_Standby(cid, stage, members, score, cmin, token_seconds))
            self.standby = tuple(new_standby)

        if not visible and not running:
            # When idle, a conservative logical KV estimate must not deadlock
            # a ready cohort that fits native chunked prefill.
            fallback = [siblings for _, _, _, siblings, _ in ready if len(siblings) <= slots]
            if fallback:
                visible.extend(r.request_id for r in fallback[0])
                slots -= len(fallback[0])
        return Plan(
            tuple(visible), refresh_at, kv_deferred, scores, tuple(fast_track), reserved,
            tuple(refill), prefix_visible=prefix_visible,
            remaining_slots=pre_ready_slots, remaining_free_blocks=pre_ready_free,
            blocked_cohorts=blocked_cohorts,
            replaced_ready_floor=min(replaced_ready_scores, default=0.0),
            fit_ran=fit_ran, standby_filtered=standby_filtered,
        )
