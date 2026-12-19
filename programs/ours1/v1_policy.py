"""Backend-independent chain admission state for the vLLM V1 port."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import json
import math
import time

from .strategy import spare_candidate, uncertain_finish
from .chain_admission import blocks, select


ABLATIONS = {
    "no_future_critical": "Omit successor stages from the feasibility critical path.",
    "no_future_work": "Omit successor stages from the remaining-work denominator.",
    "no_future_credit": "Omit successor stages from the expected credited-token numerator.",
    "masked_topo_50": "Mask 50% of workflow topologies from the FIT bank to force domain fallback.",
    "unit_reward": "Rank expected timely workflows rather than expected credited tokens.",
    "fixed_decode": "Predict at a fixed 50 ms/decode step rather than measured speed.",
    "no_cohort_packing": "Pack complete submissions member-by-member in normal FIT admission.",
    "no_kv_lookahead": "Reserve only through the next token, rather than the next 50.",
    "no_successor_boost": "Remove the 2x successor priority multiplier (not victim protection).",
    "no_standby_refill": "Do not cache and refill unselected standby cohorts.",
    "no_standby_floor": "Allow low-scoring positive new cohorts in the standby cache.",
    "no_plan_cooldown": "Remove the 15-step FIT cooldown; keep displacement throttling.",
    "no_preemption": "Disable proactive workflow displacement, not native preemption.",
    "no_fast_track": "Route ready successors through regular FIT admission.",
    "no_handoff": "Disable the 120 ms slot reservation, retaining fast-track priority.",
    "no_ft_no_preempt": "Route ready successors through regular FIT and disable proactive displacement, retaining standby refill and cohort packing.",
    "no_kv_bw_work": "Charge decode work by token count rather than HBM KV-bandwidth cost.",
    "no_kv_knee_cap": "Disable the HBM weight-parity Stage-0 active-KV working-set budget.",
    "no_median_gate": "Revert Stage-0 feasibility from median (p>=0.5) to any-donor (p>0).",
    "myopic_stage": "Omit all future stages (critical path, work, and credit) for symmetric single-stage scheduling.",
}

# Balanced 5/10 topology mask (2 short, 2 mid, 1 long; preserves 6-stage fallback).
MASKED_TOPO_50_WIDTHS = (
    (3, 1),
    (2, 2, 1),
    (1, 3, 1, 1),
    (3, 2, 1, 1),
    (1, 3, 1, 1, 1, 1),
)


DEFAULT_FAST_TRACK = False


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
    ttft_slo_s: float | None = None
    tbt_slo_s: float | None = None
    ttft_deadline_unix_s: float | None = None
    request_type: int | None = None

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
        ttft_slo = value.get("ttft_slo_s")
        tbt_slo = value.get("tbt_slo_s")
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
        request_type = value.get("request_type")
        if request_type is not None:
            if type(request_type) is not int or request_type not in (0, 1, 2):
                raise ValueError("invalid request_type")
            if request_type != 2 and tuple(widths) != (1,):
                raise ValueError("single requests require a singleton topology")
            if (request_type == 0) != (ttft_slo is not None):
                raise ValueError("request type and latency contract disagree")
        first_deadline = value.get("ttft_deadline_unix_s")
        if (ttft_slo is None) != (tbt_slo is None):
            raise ValueError("latency requires both TTFT and TBT")
        if first_deadline is not None and (
            ttft_slo is None or type(first_deadline) not in (int, float)
            or not 0 < first_deadline <= deadline
        ):
            raise ValueError("invalid absolute first-token deadline")
        if ttft_slo is not None:
            if type(ttft_slo) not in (int, float) or not (math.isfinite(ttft_slo) and ttft_slo > 0):
                raise ValueError("ttft_slo_s must be a positive finite number")
            ttft_slo = float(ttft_slo)
        if tbt_slo is not None:
            if type(tbt_slo) not in (int, float) or not (math.isfinite(tbt_slo) and tbt_slo > 0):
                raise ValueError("tbt_slo_s must be a positive finite number")
            tbt_slo = float(tbt_slo)
        return cls(
            chain_id, domain, tuple(widths), stage, member, float(deadline),
            tuple(caps), ttft_slo, tbt_slo, first_deadline, request_type,
        )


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
    stage_arrived_at: float = 0.0
    last_recheck: int = 0


def waiting_deadline(member: Member, chain: _Chain, generated: int = 0) -> float:
    """Monotonic deadline by which a waiting cohort must start executing."""
    if not generated and member.ttft_slo_s is not None and member.stage == 0:
        return min(chain.deadline, chain.stage_arrived_at + member.ttft_slo_s)
    return chain.deadline


@dataclass(frozen=True)
class RequestView:
    request_id: str
    prompt: int
    generated: int
    computed: int
    max_tokens: int
    arrival: float

    def forecast_view(self, member, cap):
        # After recompute preemption, a request can have rebuilt its prompt
        # KV but still need to replay part of its already-emitted history.
        # Its last emitted token is the input of the next decode step.
        prefill = max(0, self.prompt + max(0, self.generated - 1) - self.computed)
        return dict(
            request=self.request_id, member=member, declared_input=self.prompt,
            prompt=self.prompt, generated=self.generated, prefill_tokens=prefill,
            max_tokens=cap, arrival=self.arrival,
        )


@dataclass(frozen=True)
class Admission:
    members: tuple[str, ...]
    blocks: int
    priority: float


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
    blocked_cohorts: bool = False
    fit_ran: bool = False
    fit_deferred: bool = False
    standby_filtered: bool = False
    handoff_by_chain: dict[str, int] = field(default_factory=dict)
    admissions: tuple[Admission, ...] = ()
    wide_reserved: int = 0
    wide_target: str | None = None
    wide_admitted: tuple[str, ...] = ()
    drain_all: bool = False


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
    retained: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()
    victim_reasons: tuple[str, ...] = ()


class WorkflowPlanner:
    """Rank complete waiting cohorts and fast-track admitted successors."""

    def __init__(self, forecaster, handoff_seconds=0.12, prune_grace_seconds=3600.0,
                 wide_hold_seconds=2.0, wide_wait_seconds=1.0, ablation="full",
                 zombie_only=False, fast_track=DEFAULT_FAST_TRACK):
        if ablation != "full" and ablation not in ABLATIONS:
            raise ValueError(f"Unknown Ours1 V1 ablation: {ablation!r}")
        self.forecaster = forecaster
        self.ablation = ablation
        self.zombie_only = zombie_only
        self.fast_track = bool(fast_track) and ablation not in ("no_fast_track", "no_ft_no_preempt")
        self.handoff_seconds = 0.0 if ablation == "no_handoff" else handoff_seconds
        self.kv_horizon = 1 if ablation == "no_kv_lookahead" else 50
        self.spare_fill = False
        self.fill_count = 0
        self.risk_gate = False
        self.risk_deferrals = 0
        self.successor_boost = 1.0 if ablation == "no_successor_boost" else 2.0
        self.stage0_min_probability = 0.0 if ablation == "no_median_gate" else 0.5
        self.prune_grace_seconds = prune_grace_seconds
        self.chains = {}
        self.bindings = {}
        self._active_handoffs = set()
        self._prune_heap = []
        self.epoch = 0
        self.standby = ()
        self.wide_hold_seconds = wide_hold_seconds
        self.wide_wait_seconds = wide_wait_seconds
        self._wide_hold = None
        self._wide_candidates = ()
        self._wide_retry_at = -math.inf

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
            member.domain, member.widths, member.deadline_unix_s, member.generation_caps, member.request_type
        ) != (spec.domain, spec.widths, spec.deadline_unix_s, spec.generation_caps, spec.request_type):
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
        chain.stage_arrived_at = now
        if member.ttft_deadline_unix_s is not None:
            # Same planned arrival as replay scoring, converted once to monotonic time.
            chain.stage_arrived_at += (member.ttft_deadline_unix_s - wall_now) - member.ttft_slo_s
        self.chains[member.chain_id] = chain
        self.bindings[request_id] = (member, chain)
        self.epoch += 1

    def _end_wide_hold(self, now):
        if self._wide_hold is not None:
            self._wide_hold = None
            self._wide_retry_at = min(self._wide_retry_at, now + self.wide_hold_seconds)

    def record_dispatch(self, request_id, score, *, now=None):
        if self._wide_hold is not None and request_id in self._wide_hold[0].members:
            self._end_wide_hold(time.monotonic() if now is None else now)
            self.epoch += 1
        entry = self.bindings.get(request_id)
        if entry is not None:
            member, chain = entry
            if score is not None:
                chain.admitted_score = score
            if chain.handoff is not None and chain.handoff[0] == member.stage:
                chain.handoff = None
                self._active_handoffs.discard(member.chain_id)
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
            self._active_handoffs.discard(member.chain_id)
            chain.admitted_score = None
        last = len(member.widths) - 1
        complete = len(chain.observed.get(last, ())) == member.widths[last]
        stamp = time.monotonic() if now is None else now
        if self._wide_hold is not None and request_id in self._wide_hold[0].members:
            self._end_wide_hold(stamp)
        if chain.deadline <= stamp:
            chain.handoff = None
            self._active_handoffs.discard(member.chain_id)
            chain.admitted_score = None
        elif (
            succeeded and not chain.failed and member.stage < last
            and len(chain.observed[member.stage]) == member.widths[member.stage]
            and chain.admitted_score is not None and self.handoff_seconds > 0
        ):
            chain.handoff = (member.stage + 1, min(chain.deadline, stamp + self.handoff_seconds))
            self._active_handoffs.add(member.chain_id)
        if not chain.active and (chain.failed or complete):
            self.chains.pop(member.chain_id, None)
            self._active_handoffs.discard(member.chain_id)
        elif not chain.active:
            heapq.heappush(self._prune_heap, (chain.deadline + self.prune_grace_seconds, member.chain_id))
        self.epoch += 1

    def _prune(self, now):
        while self._prune_heap and self._prune_heap[0][0] <= now:
            _, chain_id = heapq.heappop(self._prune_heap)
            chain = self.chains.get(chain_id)
            if chain is not None and not chain.active and chain.deadline + self.prune_grace_seconds <= now:
                del self.chains[chain_id]
                self._active_handoffs.discard(chain_id)

    def has_ready_workflow(self, waiting, running, now):
        """Cheap check for whether any complete unexpired waiting cohort exists."""
        waiting_by_chain, running_by_chain = defaultdict(int), defaultdict(int)
        for r in waiting:
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                member, chain = entry
                if not chain.failed and waiting_deadline(member, chain, r.generated) > now:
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
        return blocks(dict(prompt=r.prompt, generated=r.generated, max_tokens=cap),
                      block_size, horizon=self.kv_horizon)

    def _estimate_goal(self, cid, member, chain, requests, now, token_seconds):
        arrival = min(r.arrival for r in requests)
        meta = dict(
            request_type=member.request_type, chain_domain=member.domain, stages=len(member.widths),
            widths=member.widths, observed=chain.observed,
            neighbor_cache=chain.neighbor_cache, generation_caps=member.generation_caps,
            ttft_slo_s=member.ttft_slo_s, tbt_slo_s=member.tbt_slo_s,
            elapsed_s=max(0.0, now - chain.stage_arrived_at),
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
        if self.ablation == "unit_reward" and estimate.get("remaining_work"):
            estimate = dict(estimate, expected_credited_tokens=estimate["probability"],
                            score=estimate["probability"] / estimate["remaining_work"])
        return dict(**estimate, chain=cid, stage=member.stage, deadline=chain.deadline,
                    arrival=arrival, members=views)

    def propose_displacement(self, waiting, running, *, native_blocks, free_blocks,
                             block_size, now, token_seconds, slots=0, maximum=3,
                             skip_waiting=(), handoff_by_chain=None, admissions=(), target_chain=None,
                             running_growth=None, prefix_blocks=0, wide_reserved=0):
        """Use the physical free pool; charge forecasts only for the surviving working set."""
        if not waiting or not running:
            return None
        skip_ids = set(skip_waiting)
        skip_ids.update(rid for admission in admissions for rid in admission.members)
        handoff_by_chain = handoff_by_chain or {}
        running_growth = running_growth or {}
        planned_blocks = prefix_blocks + sum(running_growth.values())
        available_now = free_blocks - planned_blocks
        pending, active = defaultdict(list), defaultdict(list)
        for r in waiting:
            if r.request_id in skip_ids:
                continue
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                member, chain = entry
                if not chain.failed and waiting_deadline(member, chain, r.generated) > now:
                    pending[member.chain_id].append(r)
        if not pending:
            return None
        for r in running:
            entry = self.bindings.get(r.request_id)
            if entry:
                active[entry[0].chain_id].append(r)

        victims = []
        for cid, requests in active.items():
            member, chain = self.bindings[requests[0].request_id]
            expired_or_failed = chain.failed or chain.deadline <= now
            if expired_or_failed:
                # No timely cohort remains to protect. Release only the members needed.
                for r in requests:
                    victims.append((0.0, 0.0, cid, (r,), native_blocks[r.request_id], "expired_or_failed"))
                continue
            if (len(requests) > maximum or
                len(requests) + len(chain.observed.get(member.stage, ())) != member.widths[member.stage]):
                continue
            goal = self._estimate_goal(cid, member, chain, requests, now, token_seconds)
            if not goal.get("supported", True):
                continue
            positive = goal["probability"] > 0
            if self.zombie_only:
                minimum = goal.get("critical_min_seconds")
                if positive or minimum is None or minimum <= chain.deadline - now:
                    continue
            if goal["probability"] > 0 and 0 < (goal.get("current_remaining_tokens") or 0) <= 16:
                continue  # Finishing a useful near-complete stage is cheaper.
            floor = goal["score"] * (2.0 if member.stage > 0 else 1.5)
            # A live request could still resume later, including a zero-probability estimate.
            recompute = sum(r.prompt + r.generated for r in requests) / self.forecaster.prefill_unit
            returned = sum(native_blocks[r.request_id] for r in requests)
            victims.append((floor, recompute, cid, requests, returned,
                            "forecast_positive" if positive else "forecast_zero"))
        if not victims:
            return None
        victims.sort(key=lambda row: (row[0], row[1], -row[4], row[2]))
        ranked_admissions = sorted(enumerate(admissions), key=lambda row: -row[1].priority)

        best = None
        best_key = (0.0, 0, 0)
        candidates = ([target_chain] if target_chain in pending else []) + [
            cid for cid in pending if cid != target_chain
        ]
        for cid in candidates:
            siblings = pending[cid]
            if cid in active:
                continue
            member, chain = self.bindings[siblings[0].request_id]
            if (chain.failed or waiting_deadline(member, chain, siblings[0].generated) <= now or
                len(siblings) + len(chain.observed.get(member.stage, ())) != member.widths[member.stage]):
                continue
            needed = sum(self.lookahead_blocks(r, block_size) for r in siblings)
            # Try the owner first. Fallback cohorts can use capacity reclaimed
            # from victims, but cannot spend the slots already banked for it.
            candidate_slots = (slots if cid == target_chain else max(0, slots - wide_reserved))
            candidate_slots += handoff_by_chain.get(cid, 0)
            need_slots = max(0, len(siblings) - candidate_slots)
            if need_slots > maximum:
                continue
            if need_slots == 0 and needed <= available_now:
                continue  # Already fits without preemption.
            goal = self._estimate_goal(cid, member, chain, siblings, now, token_seconds)
            if not goal["probability"] or not goal.get("remaining_work"):
                continue
            rep_boost = self.successor_boost if member.stage > 0 else 1.0
            picked, cost, released, floor = [], 0.0, 0, 0.0
            reasons = []
            reserved = planned_blocks
            for price, extra, _, cohort, returned, reason in victims:
                if len(picked) + len(cohort) > maximum:
                    continue
                picked.extend(r.request_id for r in cohort)
                reasons.extend([reason] * len(cohort))
                cost += extra
                released += returned
                reserved -= sum(running_growth.get(r.request_id, 0) for r in cohort)
                floor = max(floor, price)
                available = free_blocks + released - reserved
                if len(picked) >= need_slots and available >= needed:
                    adjusted = (goal["expected_credited_tokens"] / (goal["remaining_work"] + cost)) * rep_boost
                    left_slots = candidate_slots + len(picked) - len(siblings)
                    left_blocks = available - needed
                    keep = set()
                    threshold = floor
                    for i, admission in ranked_admissions:
                        width = len(admission.members)
                        if width <= left_slots and admission.blocks <= left_blocks:
                            keep.add(i)
                            left_slots -= width
                            left_blocks -= admission.blocks
                        else:
                            threshold = max(threshold, admission.priority)
                    key = (adjusted - threshold, -len(picked), len(keep))
                    if adjusted > threshold and key > best_key:
                        best_key = key
                        best = Displacement(tuple(picked), tuple(r.request_id for r in siblings),
                                            goal["score"], adjusted, threshold,
                                            retained=tuple(rid for i, row in enumerate(admissions)
                                                           if i in keep for rid in row.members),
                                            dropped=tuple(rid for i, row in enumerate(admissions)
                                                          if i not in keep for rid in row.members),
                                            victim_reasons=tuple(reasons))
            if cid == target_chain and best is not None:
                return best
        return best

    def latency_fits(self, member, chain, request, now, token_seconds):
        if member.ttft_slo_s is None:
            return True
        if self.forecaster.latency_tbt_gate and token_seconds > member.tbt_slo_s:
            return False
        if request.generated:
            return True
        remaining = max(0, request.prompt - request.computed)
        first = self.forecaster.first_token_seconds(remaining, token_seconds)
        return now + first <= waiting_deadline(member, chain)

    def _cached_fits(self, previous, candidate, now, token_seconds):
        _, member, chain, siblings, _ = candidate
        return (
            not chain.failed and chain.deadline > now and member.stage == previous.stage
            and {r.request_id for r in siblings} == set(previous.members)
            and all(self.latency_fits(member, chain, r, now, token_seconds) for r in siblings)
            and (previous.minimum is None or
                 previous.minimum * token_seconds / previous.token_seconds <= chain.deadline - now)
        )

    def _wide_reservation(self, ready, options, *, slots, free_blocks, now,
                          token_seconds, running):
        """Bank at most two free slots for one viable, already waiting cohort."""
        by_chain = {r[0]: r for r in ready}
        if self._wide_hold is not None:
            previous, until = self._wide_hold
            candidate = by_chain.get(previous.chain_id)
            if (now < until and candidate is not None and candidate[4] <= free_blocks
                and self._cached_fits(previous, candidate, now, token_seconds)):
                return previous, until
            self._end_wide_hold(now)
        if not running or not slots or self.wide_hold_seconds <= 0:
            return None, math.inf
        wakeup = math.inf
        for previous in options:
            candidate = by_chain.get(previous.chain_id)
            if (
                candidate is None or not slots < len(candidate[3]) <= 3
                or candidate[4] > free_blocks
                or not self._cached_fits(previous, candidate, now, token_seconds)
            ):
                continue
            chain = candidate[2]
            age_at = chain.stage_arrived_at + self.wide_wait_seconds
            start = max(age_at, self._wide_retry_at)
            if start > now:
                if start < chain.deadline:
                    wakeup = min(wakeup, start)
                continue
            # Do not bank slots for longer than the remaining predicted slack.
            minimum = (previous.minimum or 0) * token_seconds / previous.token_seconds
            until = min(now + self.wide_hold_seconds, chain.deadline - minimum)
            if until <= now:
                continue
            self._wide_hold = (previous, until)
            self._wide_retry_at = until + self.wide_hold_seconds
            return previous, until
        return None, wakeup

    @staticmethod
    def _handoff_slots(handoffs, slots):
        result = {}
        for cid in sorted(handoffs, key=lambda cid: (handoffs[cid].deadline, cid)):
            if not slots:
                break
            chain = handoffs[cid]
            stage = chain.handoff[0]
            widths = chain.contract.widths
            result[cid] = min(widths[stage - 1], widths[stage], slots)
            slots -= result[cid]
        return result

    def _is_feasible(self, stage, probability):
        if stage == 0 and self.stage0_min_probability > 0.0:
            return probability >= self.stage0_min_probability
        return probability > 0.0

    def _critical_bound(self, stage, goal):
        if stage == 0 and self.stage0_min_probability >= 0.5:
            median = goal.get("critical_median_seconds")
            if median is not None:
                return median
        return goal.get("critical_min_seconds")

    def plan(self, waiting, running, *, slots, free_blocks, block_size, now, token_seconds,
             reuse_standby=False, allow_fit=True, stage0_free_blocks=None):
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
                w_deadline = waiting_deadline(member, chain, r.generated)
                if chain.failed or w_deadline <= now:
                    late.append(r)
                elif not self.latency_fits(member, chain, r, now, token_seconds):
                    # Neither idle best-effort nor cached admission may bypass TTFT.
                    refresh_at = min(refresh_at, w_deadline, now + token_seconds)
                else:
                    refresh_at = min(refresh_at, w_deadline)
                    waiting_by_chain[member.chain_id].append(r)
        has_live_running = False
        for r in running:
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                running_by_chain[entry[0].chain_id].append(r)
                if not entry[1].failed and entry[1].deadline > now:
                    has_live_running = True
                    refresh_at = min(refresh_at, entry[1].deadline)

        handoffs = {}
        for cid in list(self._active_handoffs):
            chain = self.chains.get(cid)
            if (
                chain is None or chain.failed or chain.deadline <= now
                or chain.handoff is None or chain.handoff[1] <= now
            ):
                self._active_handoffs.discard(cid)
                continue
            handoffs[cid] = chain
        if handoffs:
            refresh_at = min(refresh_at, min(chain.handoff[1] for chain in handoffs.values()))

        if not waiting_by_chain:
            self.standby = ()
            self._end_wide_hold(now)
            self._wide_candidates = ()
            if not handoffs and not has_live_running:
                # Preserve the V1 late-only workflow drain, never expose
                # stale latency requests or other hidden work with ordinary traffic.
                if late and len(late) == len(waiting) and all(
                    self.bindings[r.request_id][0].ttft_slo_s is None for r in late
                ):
                    return Plan(tuple(r.request_id for r in late), refresh_at, drain_all=True)
                return Plan(tuple(r.request_id for r in ordinary), refresh_at)
            visible = [r.request_id for r in ordinary]
            rem_slots = max(0, slots - len(ordinary))
            held = self._handoff_slots(handoffs, rem_slots)
            reserved = sum(held.values())
            return Plan(tuple(visible), refresh_at, handoff_reserved=reserved,
                        prefix_visible=tuple(visible),
                        remaining_slots=rem_slots - reserved, handoff_by_chain=held)

        visible = [r.request_id for r in ordinary]
        slots = max(0, slots - len(ordinary))
        ordinary_blocks = sum(
            self.lookahead_blocks(r, block_size) for r in ordinary
        )
        free_blocks = max(0, free_blocks - ordinary_blocks)
        stage0_limited = stage0_free_blocks is not None
        stage0_free = (
            max(0, min(free_blocks, stage0_free_blocks - ordinary_blocks))
            if stage0_limited else free_blocks
        )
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
                continuations.append((chain.deadline, cid, member, chain, siblings, active, need))
            else:
                ready.append((cid, member, chain, siblings, need))

        ready_forecasts = {}

        def viable_now(cid, member, chain, requests, *, is_ready=False):
            nonlocal refresh_at
            goal = self._estimate_goal(cid, member, chain, requests, now, token_seconds)
            if is_ready:
                ready_forecasts[cid] = goal
            if not goal.get("supported", True):
                return True  # Unknown feasibility is not evidence of a zero return.
            if not goal["probability"]:
                return False
            minimum = goal.get("critical_min_seconds")
            if minimum is not None:
                refresh_at = min(refresh_at, math.nextafter(chain.deadline - minimum, math.inf))
            return True

        for _, cid, member, chain, siblings, active, need in sorted(continuations, key=lambda item: item[:2]):
            if len(siblings) <= slots and need <= free_blocks:
                if not viable_now(cid, member, chain, [*active, *siblings]):
                    continue
                visible.extend(r.request_id for r in siblings)
                slots -= len(siblings)
                free_blocks -= need
                stage0_free = max(0, min(free_blocks, stage0_free - need))
            elif len(siblings) <= slots:
                kv_deferred = True

        # Check only dispatchable successors, not a full FIT pass over the queue.
        # The fast-track priority itself is independent of the 120ms reservation.
        fast_track = []
        scores = {}
        no_fast_track = not self.fast_track
        eligible = sorted(
            (r for r in ready if r[1].stage > 0 and r[2].admitted_score is not None
             and not no_fast_track),
            key=lambda r: (-r[2].admitted_score, r[2].deadline, r[0]),
        )
        if no_fast_track:
            # Preserve the inter-stage gap reservation until the successor is
            # ready, then let ordinary FIT arbitrate it against other cohorts.
            for cid, member, chain, _, _ in ready:
                if chain.handoff is not None and chain.handoff[0] == member.stage:
                    handoffs.pop(cid, None)
                    chain.handoff = None
                    self._active_handoffs.discard(cid)
        held = self._handoff_slots(handoffs, slots)
        taken = set()
        for cid, member, chain, siblings, need in eligible:
            usable_slots = slots - sum(held.values()) + held.get(cid, 0)
            if len(siblings) <= usable_slots and need <= free_blocks:
                if not viable_now(cid, member, chain, siblings, is_ready=True):
                    held.pop(cid, None)
                    chain.handoff = None
                    self._active_handoffs.discard(cid)
                    chain.admitted_score = None
                    continue
                ids = [r.request_id for r in siblings]
                visible.extend(ids)
                fast_track.extend(ids)
                scores.update(dict.fromkeys(ids, chain.admitted_score))
                slots -= len(ids)
                free_blocks -= need
                stage0_free = max(0, min(free_blocks, stage0_free - need))
                taken.add(cid)
                held.pop(cid, None)
            elif len(siblings) <= usable_slots:
                kv_deferred = True
        if taken:
            ready = [r for r in ready if r[0] not in taken]

        reserved = sum(held.values())
        slots -= reserved
        disproven = {cid for cid, goal in ready_forecasts.items()
                     if not goal["probability"] and goal.get("supported", True)}
        cached_ready = [r for r in ready if r[0] not in disproven] if disproven else ready

        wide, wakeup = self._wide_reservation(
            cached_ready, self._wide_candidates, slots=slots, free_blocks=free_blocks, now=now,
            token_seconds=token_seconds, running=running,
        )
        refresh_at = min(refresh_at, wakeup)
        wide_admitted = ()
        if wide is not None:
            target = next(r for r in ready if r[0] == wide.chain_id)
            ids = tuple(r.request_id for r in target[3])
            if len(ids) > slots:
                return Plan(tuple(visible), refresh_at, kv_deferred, scores, tuple(fast_track),
                            reserved, prefix_visible=tuple(visible), remaining_slots=slots,
                            blocked_cohorts=True, handoff_by_chain=held, wide_reserved=slots,
                            wide_target=wide.chain_id)
            visible.extend(ids)
            wide_admitted = ids
            scores.update(dict.fromkeys(ids, wide.score))
            slots -= len(ids)
            free_blocks -= target[4]
            stage0_free = max(0, min(free_blocks, stage0_free - target[4]))
            ready.remove(target)
            self.standby = tuple(s for s in self.standby if s.chain_id != wide.chain_id)

        prefix_visible = tuple(visible)
        pre_ready_slots = slots

        refill = []
        admissions = []
        blocked_cohorts = False
        scarce = self.risk_gate and bool(running) and slots < 16
        if reuse_standby and slots and self.standby:
            by_chain = {r[0]: r for r in ready if r[0] not in disproven}
            promoted = set()
            remaining_standby = []
            for previous in self.standby:
                candidate = by_chain.get(previous.chain_id)
                if candidate is None:
                    continue
                _, cached_member, _, siblings, need = candidate
                if scarce and cached_member.request_type == 1:
                    # The old admission score lacks the tail margin. Re-evaluate
                    # this singleton on the next FIT pass rather than reusing it.
                    continue
                ids = tuple(r.request_id for r in siblings)
                if not self._cached_fits(previous, candidate, now, token_seconds):
                    continue
                if not slots or len(ids) > slots:
                    remaining_standby.append(previous)
                    if len(ids) > slots:
                        blocked_cohorts = True
                    continue
                cap_blocks = stage0_free if previous.stage == 0 else free_blocks
                if need > cap_blocks:
                    kv_deferred = True
                    blocked_cohorts = True
                    remaining_standby.append(previous)
                    continue
                visible.extend(ids)
                refill.extend(ids)
                scores.update(dict.fromkeys(ids, previous.score))
                admissions.append(Admission(
                    ids, need, previous.score * (self.successor_boost if previous.stage > 0 else 1.0)))
                promoted.add(previous.chain_id)
                slots -= len(ids)
                free_blocks -= need
                stage0_free = max(0, min(free_blocks, stage0_free - need))
            self.standby = tuple(remaining_standby)
            if promoted:
                ready = [r for r in ready if r[0] not in promoted]

        fit_ran = False
        fit_deferred = bool(ready and slots and not allow_fit)
        wide_reserved = 0
        wide_target = None
        standby_filtered = False
        if slots == 0 or not allow_fit:
            if ready:
                blocked_cohorts = True
        else:
            fit_ran = bool(ready)
            all_goals = []
            fit_goals = []
            blocked_goals = []
            wide_options = []
            for cid, member, chain, siblings, need in ready:
                goal = ready_forecasts.get(cid)
                if goal is None:
                    goal = self._estimate_goal(cid, member, chain, siblings, now, token_seconds)
                if scarce and member.request_type == 1 and uncertain_finish(goal):
                    self.risk_deferrals += 1
                    continue
                all_goals.append(goal)
                if goal["probability"] == 0 and goal.get("supported", True):
                    chain.admitted_score = None
                feasible = self._is_feasible(member.stage, goal["probability"])
                if feasible and 2 <= len(siblings) <= 3:
                    wide_options.append(_Standby(
                        cid, member.stage, tuple(r.request_id for r in siblings),
                        goal["score"], self._critical_bound(member.stage, goal), token_seconds,
                    ))
                cap_blocks = stage0_free if member.stage == 0 else free_blocks
                fits_cohort = len(siblings) <= slots and need <= cap_blocks
                fits_member = self.ablation == "no_cohort_packing" and any(
                    self.lookahead_blocks(r, block_size) <= cap_blocks for r in siblings
                )
                if fits_cohort or fits_member:
                    fit_goals.append(goal)
                else:
                    if len(siblings) <= slots and need > cap_blocks:
                        kv_deferred = True
                    if feasible:
                        blocked_cohorts = True
                    blocked_goals.append(goal)

            continued = {goal["chain"] for goal in all_goals if goal["stage"] > 0}
            fit_goals.sort(key=lambda g: (
                -g["score"] * (self.successor_boost if g["chain"] in continued else 1.0),
                g["deadline"], g["arrival"], g["chain"],
            ))
            wide_options.sort(key=lambda row: (
                -row.score * (self.successor_boost if row.stage > 0 else 1.0), row.chain_id,
            ))
            if ready:
                self._wide_candidates = tuple(wide_options)
            wide = None
            if not wide_admitted:
                wide, wakeup = self._wide_reservation(
                    ready, wide_options, slots=slots, free_blocks=free_blocks, now=now,
                    token_seconds=token_seconds, running=running,
                )
                refresh_at = min(refresh_at, wakeup)
            if wide is not None:
                # No cohort was admitted by this FIT pass; retain its nominees.
                wide_reserved = slots
                wide_target = wide.chain_id
                chosen, decisions = set(), ()
                blocked_goals = all_goals
            else:
                chosen, decisions = select(
                    fit_goals, free_blocks, slots, block_size,
                    continued_chains=continued, continued_incumbent_factor=self.successor_boost,
                    use_cohort=self.ablation != "no_cohort_packing",
                    reservation_horizon=self.kv_horizon,
                    allow_first_member_overbudget=self.ablation != "no_cohort_packing",
                    stage0_capacity=(stage0_free if stage0_limited else None),
                    stage0_min_probability=self.stage0_min_probability,
                )
            if chosen is None:
                # No usable FIT donor: do not let unknown feasibility make
                # supported, already disproven candidates bypass the check.
                unknown = (g for g in fit_goals if not g.get("supported", True))
                for g in sorted(unknown, key=lambda goal: goal["arrival"]):
                    views = g["members"]
                    need = sum(blocks(v, block_size, horizon=self.kv_horizon) for v in views)
                    budget = stage0_free if g["stage"] == 0 else free_blocks
                    if len(views) <= slots and need > budget:
                        kv_deferred = True
                    if len(views) <= slots and need <= budget:
                        ids = tuple(v["request"] for v in views)
                        visible.extend(ids)
                        admissions.append(Admission(ids, need, math.inf))
                        slots -= len(views)
                        free_blocks -= need
                        stage0_free = max(0, stage0_free - need)
            else:
                spent = 0
                charges = {
                    v["request"]: blocks(v, block_size, horizon=self.kv_horizon)
                    for g in fit_goals for v in g["members"]
                } if self.ablation == "no_cohort_packing" else None
                for row in decisions:
                    if not row["selected"]:
                        continue
                    if row["admit_tier"] == "best_effort_single" and (running or visible):
                        continue
                    visible.extend(row["selected"])
                    slots -= len(row["selected"])
                    charge = (row["reservation_blocks"] if charges is None else
                              sum(charges[rid] for rid in row["selected"]))
                    spent += charge
                    if row["probability"] > 0:
                        scores.update(dict.fromkeys(row["selected"], row["score"]))
                    priority = row["score"] * (self.successor_boost if row["stage"] > 0 else 1.0)
                    admissions.append(Admission(tuple(row["selected"]), charge, priority))
                free_blocks = max(0, free_blocks - spent)
                stage0_free = max(0, min(free_blocks, stage0_free - spent))
                for row in decisions:
                    if self._is_feasible(row["stage"], row["probability"]) and not row["selected"]:
                        blocked_cohorts = True
                        cap_blocks = stage0_free if row["stage"] == 0 else free_blocks
                        if len(row["members"]) <= slots and row["reservation_blocks"] > cap_blocks:
                            kv_deferred = True

            if self.spare_fill and not wide_reserved and not visible and running:
                extra = spare_candidate(decisions, self.bindings, slots, stage0_free, token_seconds)
                if extra is not None:
                    ids = tuple(extra["members"])
                    charge = extra["reservation_blocks"]
                    visible.extend(ids)
                    scores.update(dict.fromkeys(ids, extra["score"]))
                    admissions.append(Admission(ids, charge, extra["score"]))
                    slots -= 1
                    free_blocks -= charge
                    stage0_free -= charge
                    self.fill_count += 1

            # Build standby strictly from UNSELECTED positive cohorts (including wider cohorts).
            admitted_st0 = [
                r["score"] for r in decisions
                if r["stage"] == 0 and r["selected"] and self._is_feasible(0, r["probability"])
                and r["admit_tier"] != "best_effort_single"
            ]
            floor = 0.0 if self.ablation == "no_standby_floor" else 0.85 * min(admitted_st0, default=0.0)
            unselected = []
            for row in decisions:
                if self._is_feasible(row["stage"], row["probability"]) and not row["selected"]:
                    unselected.append((
                        row["chain"], row["stage"], tuple(row["members"]),
                        row["score"], self._critical_bound(row["stage"], row), row["deadline"],
                    ))
            for g in blocked_goals:
                if self._is_feasible(g["stage"], g["probability"]):
                    unselected.append((
                        g["chain"], g["stage"], tuple(v["request"] for v in g["members"]),
                        g["score"], self._critical_bound(g["stage"], g), g["deadline"],
                    ))
            unselected.sort(key=lambda item: (
                -item[3] * (self.successor_boost if item[1] > 0 else 1.0), item[5], item[0],
            ))
            new_standby = []
            for cid, stage, members, score, cmin, _ in unselected:
                if stage == 0 and floor > 0.0 and score < floor:
                    standby_filtered = True
                    continue
                new_standby.append(_Standby(cid, stage, members, score, cmin, token_seconds))
            self.standby = () if self.ablation == "no_standby_refill" else tuple(new_standby)
            if self.ablation == "no_standby_refill":
                standby_filtered = False

        if not visible and not running:
            # When idle, admit a ready cohort only when both the physical KV
            # pool and the Stage-0 knee cap can fund native chunked prefill.
            fallback = [
                siblings for _, member, _, siblings, need in ready
                if len(siblings) <= slots
                and need <= free_blocks
                and (member.stage != 0 or not stage0_limited or need <= stage0_free)
            ]
            if fallback:
                visible.extend(r.request_id for r in fallback[0])
                slots -= len(fallback[0])
        return Plan(
            tuple(visible), refresh_at, kv_deferred, scores, tuple(fast_track), reserved,
            tuple(refill), prefix_visible=prefix_visible,
            remaining_slots=pre_ready_slots,
            blocked_cohorts=blocked_cohorts,
            fit_ran=fit_ran, fit_deferred=fit_deferred, standby_filtered=standby_filtered,
            handoff_by_chain=held, admissions=tuple(admissions), wide_reserved=wide_reserved,
            wide_target=wide_target, wide_admitted=wide_admitted,
        )
