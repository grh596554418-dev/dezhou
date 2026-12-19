"""Conditional future squid awards under fixed Plackett–Luce rates.

The current hand comes from the solver's unmodified main-pot distribution.
Only future *new* awards are ranked. Ties and wins by existing holders leave
the round unchanged. Continuation assumes the same nine seats until payout.
"""
from functools import lru_cache
from math import fsum, isfinite
from sys import float_info

from .g54.poker_math.squid_round import SEATS, SquidRound


@lru_cache(maxsize=1024)
def _last(rates):
    """Subset DP, ordered by weight. Relabellings share cached subproblems."""
    if len(rates) == 1:
        return (1.,)
    # Each child rescales its own surviving weights. Large finite rates may
    # otherwise overflow when summed, or erase small rates in later subsets.
    relative = [w / rates[-1] for w in rates]
    total = fsum(relative)
    payer = [0.] * len(rates)
    for i, weight in enumerate(relative):
        probability = weight / total
        child = _last(rates[:i] + rates[i+1:])
        for j, risk in enumerate(child):
            payer[j + (j >= i)] += probability * risk
    return tuple(payer)


def _continuation(missing, rates):
    seats = sorted(missing, key=lambda s: (rates[s-1], s))
    risk = [0.] * len(SEATS)
    for s, p in zip(seats, _last(tuple(rates[s-1] for s in seats)), strict=True):
        risk[s-1] = p
    return risk


def _project(state, distributions, rates):
    if not isinstance(state, SquidRound) or state.complete or state.big_blind not in (4, 6):
        raise ValueError("Expected an open 2/4 or 3/6 squid round")
    if (not isinstance(rates, (list, tuple)) or len(rates) != len(SEATS)
            or any(type(w) not in (int, float) or not 0 < w <= float_info.max for w in rates)):
        raise ValueError("Expected nine positive finite rates in seat order")
    missing = SEATS - state.holders
    children = {}
    results = []
    for awards in distributions:
        if not isinstance(awards, dict):
            raise ValueError("Expected a distribution of current main-pot awards")
        payer = [0.] * len(SEATS)
        for seat, mass in awards.items():
            if (type(mass) not in (int, float) or not 0 <= mass <= 1
                    or seat is not None and (type(seat) is not int or seat not in SEATS
                                             or mass and seat not in missing)):
                raise ValueError("Invalid new award")
            if not mass:
                continue
            if seat not in children:
                children[seat] = _continuation(missing - {seat}, rates)
            for i, risk in enumerate(children[seat]):
                payer[i] += mass * risk
        if abs(fsum(awards.values()) - 1.) > 1e-12:
            raise ValueError("Award probabilities must sum to one")
        transfer = [state.payment_per_winner * (1. - len(SEATS)*p) for p in payer]
        if (any(not 0 <= p <= 1.+1e-12 for p in payer) or any(payer[s-1] for s in state.holders)
                or abs(fsum(payer) - 1.) > 1e-12 or abs(fsum(transfer)) > 1e-8):
            raise ArithmeticError("Payer mass or net transfers did not reconcile")
        results.append(dict(payer=payer, transfer=transfer))
    return results


def project(state, awards, rates):
    """Return nine-seat payer and transfer vectors for explicit future rates.

    awards maps a newly acquiring seat to its probability in this hand. None
    includes all ties and all sole main-pot wins by existing holders.
    """
    return _project(state, [awards], rates)[0]


def _leaders(values):
    best = max(values)
    return [i for i, value in enumerate(values) if best - value <= 1e-8]


def diagnose(state, hero, rows, reference, details, speeds):
    """Compare neutral EV leaders. No new solver columns or policy inputs."""
    if (type(hero) is not int or hero not in SEATS or not rows or len(details) != len(rows)
            or tuple(speeds) != (1., .5, 2.)):
        raise ValueError("Expected aligned squid candidates and hero speed columns")
    points = [reference, *details]
    distributions = [{None: r["no_award"], **dict(enumerate(r["award"], 1))} for r in points]
    max_mass_error = max_net_error = 0.

    def scenario(seat, rate):
        nonlocal max_mass_error, max_net_error
        rates = [1.] * len(SEATS)
        rates[seat-1] = rate
        projected = _project(state, distributions, rates)
        for item in projected:
            max_mass_error = max(max_mass_error, abs(fsum(item["payer"]) - 1.))
            max_net_error = max(max_net_error, abs(fsum(item["transfer"])))
        return projected

    # Independent comparison against the legacy exchangeable closed form.
    # Compare all nine at equal rates and the hero under both speed changes.
    max_error = 0.
    for j, speed in enumerate(speeds):
        for point, check in zip(points, scenario(hero, speed), strict=True):
            max_error = max(max_error, abs(check["transfer"][hero-1] - point["transfer"][j]),
                            abs(check["payer"][hero-1] - point["payer"][j]))
            if j == 0:
                for field in ("payer", "transfer"):
                    max_error = max(max_error, *(abs(a-b) for a,b in zip(
                        check[field], point["audit"][field], strict=True)))
    if max_error > 1e-8 or any(not isfinite(row[k]) for row in rows
                               for k in ("chip_ev", "squid_ev", "total_ev")):
        raise ArithmeticError("Weighted DP disagrees with existing squid projection")

    neutral = [r["total_ev"] for r in rows]
    leaders = _leaders(neutral)
    stresses = []
    for seat in sorted(SEATS - state.holders - {hero}):
        for rate in (.5, 2.):
            ref, *outcomes = scenario(seat, rate)
            ref_net = ref["transfer"][hero-1]
            delta = [entry["transfer"][hero-1] - ref_net for entry in outcomes]
            totals = [r["chip_ev"] + d for r,d in zip(rows, delta, strict=True)]
            top = _leaders(totals)
            change = "none"
            if set(top).isdisjoint(leaders):
                same = any(rows[i]["action"] == rows[j]["action"] for i in top for j in leaders)
                change = "size" if same else "action"
            stresses.append(dict(seat=seat, rate=rate, reference_transfer=ref_net,
                                 squid_ev=delta, total_ev=totals, leaders=top, change=change))

    intervals = []
    for i, (r, point) in enumerate(zip(rows, details, strict=True)):
        total = [neutral[i], *(s["total_ev"][i] for s in stresses)]
        delta = [r["squid_ev"], *(s["squid_ev"][i] for s in stresses)]
        intervals.append(dict(action=point["action"], target=point["target"], plan=point["plan"],
                              chip_ev=r["chip_ev"], squid_ev=r["squid_ev"], total_ev=neutral[i],
                              squid_range=[min(delta), max(delta)], total_range=[min(total), max(total)]))
    common = [i for i in leaders if all(i in s["leaders"] for s in stresses)]
    return dict(method="plackett_luce_subset_dp", calibrated=False, used_for_policy=False,
                assumption="One nonholder opponent at a time, all other rates 1 until payout. "
                           "Current main-pot and chip EV fixed. Seat membership unchanged.",
                criterion="neutral_ev_before_robust_policy", units="chips",
                reference_plan=reference["plan"], reference_target=reference["target"],
                rows=intervals, neutral_leaders=leaders, scenarios=stresses,
                common_leaders=common,
                leader_changed=any(s["change"] != "none" for s in stresses),
                max_parity_error=max_error, max_mass_error=max_mass_error,
                max_transfer_residual=max_net_error)
