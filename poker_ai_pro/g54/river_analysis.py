"""Exact offline sensitivity over reviewed river response and settlement leaves."""
from fractions import Fraction
from itertools import combinations, product
from math import prod

SENSITIVITY_GRID = tuple(Fraction(p, 100) for p in range(5, 51, 5))


def class_reweight(row, bluff_probability):
    """Preserve within-class weights while assigning the two classes exact mass."""
    if not 0 <= bluff_probability <= 1:
        raise ValueError("Bluff fraction must be between zero and one.")
    combos = [tuple(sorted(cards)) for cards, _, _ in row]
    if (len(combos) != len(set(combos)) or any(type(weight) is not int or weight <= 0
            or kind not in ("VALUE","BLUFF") for _,weight,kind in row)):
        raise ValueError("Range combos must be unique, positive and partitioned.")
    sums = {c:sum(weight for _,weight,kind in row if kind==c) for c in ("VALUE","BLUFF")}
    if not all(sums.values()):
        raise ValueError("Both audited range classes are required.")
    return {tuple(sorted(cards)): Fraction(weight,sums[kind])*(bluff_probability if kind=="BLUFF" else 1-bluff_probability)
            for cards,weight,kind in row}


def joint_deals(rows, dead, *, check=lambda:None):
    """Normalize exact joint weight after enforcing known and cross-seat blockers."""
    seats=sorted(rows)
    if not seats or prod(len(rows[s]) for s in seats)>4096:
        raise ValueError("Audited research support exceeds the exact joint enumeration limit.")
    weighted={}
    for entries in product(*(rows[seat].items() for seat in seats)):
        check()
        used=set(dead)
        for cards, weight in entries:
            if weight<0:
                raise ValueError("Negative physical combo weight.")
            if not weight or len(cards)!=2 or len(set(cards))!=2 or used.intersection(cards):
                break
            used.update(cards)
        else:
            key=tuple((seat,cards) for seat,(cards,_) in zip(seats,entries,strict=True))
            weighted[key]=prod(w for _,w in entries)
    mass=sum(weighted.values())
    if not mass:
        raise ValueError("No compatible joint deals.")
    return {key:weight/mass for key,weight in weighted.items()},mass


def payoff_kernel(ev, original_probabilities):
    """Recover per-physical-deal conditional EVs from fully validated EV leaves."""
    found={}
    for action,row in ev["actions"].items():
        if row["calculation_status"]!="COMPLETE":
            raise ValueError("Sensitivity needs complete audited action EV.")
        totals={key:Fraction(0) for key in original_probabilities}
        payoffs=totals.copy()
        for leaf in row["branches"]:
            holding=tuple((int(seat),tuple(cards)) for seat,cards in leaf["river_deal"])
            weight=Fraction(*leaf["branch_probability"])
            if holding not in totals:
                raise ValueError("Unexpected river deal in EV leaf.")
            totals[holding]+=weight
            value=Fraction(leaf["net_payoff"])
            if "squid_ev_in_table_chips_fraction" in row:
                hero=ev["squid_hero_seat"]
                ledger=leaf["squid"]["transfer_ev_by_seat"]
                value+=Fraction(*(ledger[hero] if hero in ledger else ledger[str(hero)]))*Fraction(*ev["squid_conversion"])
            payoffs[holding]+=value*weight
        if totals!=original_probabilities:
            raise ValueError("Action tree loses or duplicates conditional probability mass.")
        found[action]={key:payoffs[key]/weight for key,weight in totals.items()}
    return found


def study(ranges, dead, seat, kernel, *, grid=SENSITIVITY_GRID, check=lambda:None):
    """Sweep one seat while preserving all other range weights and response kernels."""
    def evaluate(p):
        rows={s:{cards:Fraction(weight) for cards,weight,_ in row} for s,row in ranges.items()}
        rows[seat]=class_reweight(ranges[seat],p)
        probabilities,mass=joint_deals(rows,dead,check=check)
        values={action:sum(probability*payoff[deal] for deal,probability in probabilities.items())
                for action,payoff in kernel.items()}
        return values,mass
    grid=tuple(grid)
    if len(grid)<2 or tuple(sorted(set(grid)))!=grid:
        raise ValueError("Sensitivity grid must contain increasing distinct points.")
    output=[]
    unique_best=set()
    for p in grid:
        values,_=evaluate(p)
        ranking=sorted(values,key=lambda action:(-values[action],action))
        leaders=tuple(key for key in ranking if values[key]==values[ranking[0]])
        unique_best.update(leaders)
        output.append(dict(target_bluff_probability=p,ev=values,ranking=ranking,best=leaders,
                           best_vs_second=values[ranking[0]]-values[ranking[1]]))
    low,high=grid[0],grid[-1]
    left,lmass=evaluate(low)
    right,rmass=evaluate(high)
    crossings=[]
    for a,b in combinations(left,2):
        # After restoring the common normalization denominator, each EV
        # difference is affine for a single-seat class-mass intervention.
        delta_left=(left[a]-left[b])*lmass
        delta_right=(right[a]-right[b])*rmass
        if delta_left==delta_right or delta_left*delta_right>0:
            continue
        cross=low+(high-low)*(-delta_left)/(delta_right-delta_left)
        at,_=evaluate(cross)
        if at[a]!=at[b]:
            raise ValueError("Conditional dependence invalidates the affine crossing model.")
        crossings.append(dict(pair=(a,b),probability=cross,ev=at[a],
                              crosses_at_top=at[a]==max(at.values())))
        if at[a]==max(at.values()):
            unique_best.update((a,b))
    return dict(status="DECISION_SENSITIVE" if len(unique_best)>1 else "STABLE_IN_GRID",
                target_seat=seat,rows=output,crossings=crossings,
                scope="CONDITIONAL_MODEL_SENSITIVITY",formal_release=False)
