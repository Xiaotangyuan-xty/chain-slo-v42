"""Backend-independent chain admission state for the vLLM V1 port."""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math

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


class WorkflowPlanner:
    """Rank complete waiting cohorts without evicting V1's running requests."""

    def __init__(self, forecaster):
        self.forecaster = forecaster
        self.chains = {}
        self.bindings = {}
        self.epoch = 0

    def register(self, request_id, member, *, now, wall_now):
        if request_id in self.bindings:
            raise ValueError("duplicate workflow request ID")
        self._prune(now)
        chain = self.chains.get(member.chain_id)
        if chain is None:
            if member.stage != 0:
                raise ValueError("chain did not start at stage 0")
            chain = _Chain(member, now + (member.deadline_unix_s - wall_now))
        spec = chain.contract
        if (
            member.domain, member.widths, member.deadline_unix_s, member.generation_caps
        ) != (spec.domain, spec.widths, spec.deadline_unix_s, spec.generation_caps):
            raise ValueError("inconsistent metadata in one chain")
        if chain.failed:
            raise ValueError("cannot continue an aborted chain")
        if any(len(chain.observed.get(i, ())) != member.widths[i] for i in range(member.stage)):
            raise ValueError("request arrived before the previous stage completed")
        slot = (member.stage, member.member)
        if slot in chain.active or member.member in chain.observed.get(member.stage, ()):
            raise ValueError("duplicate member in one stage")
        chain.active[slot] = request_id
        self.chains[member.chain_id] = chain
        self.bindings[request_id] = (member, chain)
        self.epoch += 1

    def finish(self, request_id, *, succeeded, prompt, generated):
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
        last = len(member.widths) - 1
        complete = len(chain.observed.get(last, ())) == member.widths[last]
        if not chain.active and (chain.failed or complete):
            self.chains.pop(member.chain_id, None)
        self.epoch += 1

    def _prune(self, now):
        for chain_id, chain in list(self.chains.items()):
            if not chain.active and chain.deadline <= now:
                del self.chains[chain_id]

    def lookahead_blocks(self, r, block_size):
        entry = self.bindings.get(r.request_id)
        if entry:
            member, _ = entry
            cap = member.generation_caps[member.stage] if member.generation_caps else r.max_tokens
        else:
            cap = r.max_tokens
        return blocks(dict(prompt=r.prompt, generated=r.generated, max_tokens=cap), block_size)

    def plan(self, waiting, running, *, slots, free_blocks, block_size, now, token_seconds):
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
        if not waiting_by_chain:
            # Native ordering when there is no eligible workflow to prioritize.
            return Plan(tuple(r.request_id for r in waiting), refresh_at)
        for r in running:
            entry = self.bindings.get(r.request_id)
            if entry is not None:
                running_by_chain[entry[0].chain_id].append(r)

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

        goals = []
        for cid, member, chain, siblings, need in ready:
            if len(siblings) > slots:
                continue
            if need > free_blocks:
                kv_deferred = True
                continue
            meta = dict(
                chain_domain=member.domain, stages=len(member.widths),
                widths=member.widths, observed=chain.observed,
                neighbor_cache=chain.neighbor_cache,
                generation_caps=member.generation_caps,
            )
            views = [
                r.forecast_view(self.bindings[r.request_id][0].member,
                                member.generation_caps[member.stage]
                                if member.generation_caps else r.max_tokens)
                for r in siblings
            ]
            estimate = self.forecaster.estimate(
                meta, member.stage, views, chain.deadline - now, token_seconds
            )
            goals.append(dict(
                **estimate, chain=cid, stage=member.stage, deadline=chain.deadline,
                arrival=min(r.arrival for r in siblings), members=views,
            ))
        continued = {goal["chain"] for goal in goals if goal["stage"] > 0}
        goals.sort(key=lambda g: (
            -g["score"] * (2.0 if g["chain"] in continued else 1.0),
            g["deadline"], g["arrival"], g["chain"],
        ))
        chosen, decisions = select(
            goals, free_blocks, slots, block_size,
            continued_chains=continued, continued_incumbent_factor=2.0,
        )
        if chosen is None:
            # No usable FIT donor: expose only whole cohorts, in arrival order.
            for g in sorted(goals, key=lambda goal: goal["arrival"]):
                views = g["members"]
                need = sum(blocks(v, block_size) for v in views)
                if len(views) <= slots and need <= free_blocks:
                    visible.extend(v["request"] for v in views)
                    slots -= len(views)
                    free_blocks -= need
        else:
            for row in decisions:
                visible.extend(row["selected"])
            slots -= len(chosen)
            spent = sum(row["reservation_blocks"] for row in decisions if row["selected"])
            kv_deferred |= any(
                row["probability"] > 0 and not row["selected"]
                and len(row["members"]) <= slots and row["reservation_blocks"] > free_blocks - spent
                for row in decisions
            )

        if not visible and not running:
            # When idle, a conservative logical KV estimate must not deadlock
            # a ready cohort that fits native chunked prefill.
            fallback = [siblings for _, _, _, siblings, _ in ready if len(siblings) <= slots]
            if fallback:
                visible.extend(r.request_id for r in fallback[0])
                slots -= len(fallback[0])
        if slots > 0:
            # Expired/failed workflows remain best effort; native vLLM may
            # complete them or the replay driver can cancel them at cutoff.
            visible.extend(r.request_id for r in late[:slots])
        return Plan(tuple(visible), refresh_at, kv_deferred)
