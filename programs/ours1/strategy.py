"""Optional scheduler policies. Empty flags reproduce the frozen planner."""

def flags(value):
    if value not in ("", "A", "B", "C", "AB", "AC", "BC", "ABC",
                     "D", "BD", "CD", "BCD", "E", "BE", "DE", "BDE"):
        raise ValueError(f"invalid policy flags: {value!r}")
    return value


def spare_candidate(decisions, bindings, slots, capacity, token_seconds):
    """Use one spare slot after normal placement, leaving room for successors."""
    if slots < 8 or token_seconds >= 0.085:
        return None
    candidates = (
        row for row in decisions
        if row["stage"] == 0 and len(row["members"]) == 1
        and 0.30 <= row["probability"] < 0.5 and row["score"] > 0
        and row["reservation_blocks"] <= capacity
        and bindings[row["members"][0]][0].request_type == 1
    )
    return max(candidates, key=lambda row: row["score"], default=None)


def tail_pressure(running, waiting, capacity):
    """Check tails only when competing waiters outnumber the spare slots."""
    return running * 8 >= capacity * 7 and waiting > max(0, capacity - running)


def tail_at_risk(estimate):
    """Protect likely finishes and requests whose accrued credit warrants continuing."""
    return (estimate is not None and estimate.probability <= 0.25
            and estimate.credit_per_weighted_token < 0.65)


def refill_due(slots, seconds, elapsed_steps, new_arrival):
    """Spend planner CPU only when a new request could use idle capacity."""
    return new_arrival and slots >= 8 and seconds < 0.085 and elapsed_steps >= 3


def uncertain_finish(goal):
    """Require one standard error above even odds when slots are scarce.

    Use the maximum Bernoulli standard error. Nearest-neighbour samples are
    correlated, so this is a margin heuristic, not a confidence interval.
    """
    donors = goal.get("donors", 0)
    if not donors or not goal.get("supported", True):
        return False
    return 0.5 <= goal["probability"] < 0.5 + 0.5 / donors ** 0.5
