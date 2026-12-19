"""Incremental EV from the decision point using explicit weighted branches."""

from dataclasses import dataclass
from fractions import Fraction

from .ledger import Ledger, chips, seat_number
from .settlement import Settlement


@dataclass(frozen=True, slots=True)
class Branch:
    label: str
    weight: Fraction
    ledger: Ledger
    settlement: Settlement
    decision_index: int


@dataclass(frozen=True, slots=True)
class ActionValue:
    action: str
    poker_ev: Fraction | None
    net_ev: Fraction | None
    unresolved: tuple[str, ...]
    branches: tuple[dict, ...]


def incremental_ev(action, hero, branches):
    seat_number(hero)
    branches = tuple(branches)
    if not branches or any(type(b.weight) not in (int, Fraction) or b.weight <= 0 for b in branches):
        raise ValueError("Provide explicit positive integer or rational branch weights.")
    total_weight = sum(b.weight for b in branches)
    issues = set()
    details = []
    prefix = None
    for branch in branches:
        entries = branch.ledger.entries
        index = chips(branch.decision_index, "decision_index")
        if index > len(entries) or hero not in branch.ledger.dealt:
            raise ValueError("Decision point or player does not belong to the ledger.")
        history = (branch.ledger.dealt, entries[:index])
        if prefix is not None and prefix != history:
            raise ValueError("Branches must share the same ledger before the decision.")
        prefix = history
        settled = branch.settlement
        actual_in = sum(e.amount for e in entries if e.kind in {"ante", "blind", "wager"})
        actual_refunds = tuple((seat, amount) for seat, amount in branch.ledger.balances("refund").items()
                               if amount)
        if settled.total_in != actual_in or settled.refunds != actual_refunds:
            raise ValueError("Settlement does not match the ledger.")
        spend = sum(e.amount for e in entries[index:]
                    if e.seat == hero and e.kind in {"ante", "blind", "wager"})
        refunds = sum(e.amount for e in entries[index:] if e.seat == hero and e.kind == "refund")
        payout = dict(settled.payouts).get(hero, 0) if settled.payouts is not None else None
        poker = payout+refunds-spend if payout is not None else None
        issues.update(settled.unresolved)
        if poker is None:
            issues.add("poker_payout_unresolved")
        extras = 0
        extras_known = True
        for account in settled.extras:
            if account.status == "unknown":
                extras_known = False
            for entry in account.entries:
                if entry.seat != hero:
                    continue
                if entry.after_decision is None and entry.amount:
                    issues.add(f"{account.kind}_decision_timing_unknown")
                    extras_known = False
                elif entry.after_decision:
                    extras += entry.amount
        net = poker+extras if poker is not None and extras_known else None
        details.append({"label": branch.label, "probability": Fraction(branch.weight)/total_weight,
                        "scenario_rules": settled.assumptions.label, "new_contribution": spend,
                        "future_refunds": refunds, "payout": payout, "external_net": extras if extras_known else None,
                        "poker": poker, "net": net})

    def expectation(key):
        return sum(row[key]*row["probability"] for row in details) if all(
            row[key] is not None for row in details) else None

    return ActionValue(action, expectation("poker"), expectation("net"), tuple(sorted(issues)), tuple(details))


def single_pool_call(cost, net_pool_including_call, share):
    """All action is closed after the call; share includes any tie equity."""
    chips(cost, "cost", 1)
    chips(net_pool_including_call, "net pool", cost)
    if type(share) not in (int, Fraction) or not 0 <= share <= 1:
        raise ValueError("Equity share must be a rational from 0 to 1.")
    return {"break_even_share": Fraction(cost, net_pool_including_call),
            "poker_ev": net_pool_including_call*Fraction(share)-cost}
