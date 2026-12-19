"""Expose the squid settlement already included in the neutral strategy payoffs."""
from math import fsum, isfinite

from .base73 import ACQUISITION, transfer
from .g54.poker_math.squid_round import SEATS, WINNER_COUNT
from .squid_audit79 import audit_round
from .dynamic_ev165 import Dynamic, project
from .squid99 import diagnose
from .squid108 import bounds


def _project(state, hero, plan, outcomes, denominator):
    """Index zero denotes a main-pot tie. Indices 1..9 denote sole winners."""
    if (len(outcomes)!=len(SEATS)+1 or not denominator>0
            or any(not isfinite(x) or x<0 for x in outcomes)
            or abs(fsum(outcomes)-denominator)>1e-9):
        raise ArithmeticError("Incomplete main-pot outcome distribution")
    kind,target = plan
    split = outcomes[0]/denominator
    held = fsum(outcomes[s] for s in state.holders)/denominator
    award = [0. if s in state.holders else outcomes[s]/denominator for s in sorted(SEATS)]
    none = min(1.,split+held)
    own = award[hero-1]
    peers = fsum(p for s,p in enumerate(award,1) if s!=hero)
    payment = state.payment_per_winner
    if isinstance(state, Dynamic):
        payer, net, check = project(state,hero,own,peers,none,ACQUISITION)
        return dict(action="CHECK" if kind=="CHECK_FREE" else kind,target=target,plan=kind,
                    split=split,holder_win=held,no_award=none,award=award,hero_award=own,
                    payer=payer,transfer=net,audit=check)
    missing = len(SEATS)-len(state.holders)
    check = audit_round(state,hero,{None:none,**dict(enumerate(award,1))})
    payer,net = [],[]
    for speed,entry in zip(ACQUISITION,check["sensitivity"],strict=True):
        # Future speeds change only the continuation after the observed hand.
        # A current holder's eventual +6 BB is fixed across all candidates.
        value = (float(payment) if hero in state.holders else
                 fsum((own*payment,peers*transfer(missing-1,speed,state.big_blind),
                       none*transfer(missing,speed,state.big_blind))))
        risk = (payment-value)/(len(SEATS)*payment)
        if (entry["speed"]!=speed or abs(entry["hero_transfer"]-value)>1e-8
                or abs(entry["hero_risk"]-risk)>1e-10):
            raise ArithmeticError("All-seat and hero squid settlement disagree")
        payer.append(min(1.,max(0.,risk)))
        net.append(value)
    return dict(action="CHECK" if kind=="CHECK_FREE" else kind,target=target,plan=kind,
                split=split,holder_win=held,no_award=none,award=award,hero_award=own,
                payer=payer,transfer=net,audit=check)


def _leaders(rows, field):
    best = max(r[field] for r in rows)
    return [i for i,r in enumerate(rows) if best-r[field]<=1e-8]


def summarize(state, hero, rows, plans, reference, outcomes, samples, *,
              payoff=None, enumerated_combos=None):
    """Use the actual reference plan, including when CHECK_FREE won its comparison.

    The break-even amount is a budget for lost chip EV relative to that
    reference. It is not a bet target or an additional bonus on top of EV.
    """
    if state.complete or hero not in SEATS or reference not in outcomes:
        raise ValueError("An open verified squid round and reference are required")
    denominator = 1. if enumerated_combos is not None else samples
    def project(plan):
        return _project(state,hero,plan,outcomes[plan],denominator)
    ref = project(reference)
    ref.update(delta=[0.]*len(ACQUISITION),break_even_extra=[0.]*len(ACQUISITION))
    details = []
    for i,(row,plan) in enumerate(zip(rows,plans,strict=True)):
        info = project(plan)
        delta = [a-b for a,b in zip(info["transfer"],ref["transfer"],strict=True)]
        info.update(delta=delta,break_even_extra=[max(0.,x) for x in delta])
        if ((info["action"],info["target"])!=(row["action"],row["target"])
                or abs(delta[0]-row["squid_ev"])>1e-6
                or abs(row["chip_ev"]+delta[0]-row["total_ev"])>1e-6):
            raise ArithmeticError("Squid settlement does not reconcile to this candidate")
        if payoff is not None:
            # The first block of columns has neutral response odds. For a
            # holder all three speeds coincide and the solver retained only one.
            n = 1 if hero in state.holders else len(ACQUISITION)
            if any(abs(row["chip_ev"]+delta[j]-payoff[i][j])>1e-6 for j in range(n)):
                raise ArithmeticError("Squid speed columns do not reconcile")
        details.append(info)
    chips = _leaders(rows,"chip_ev")
    totals = _leaders(rows,"total_ev")
    common = [i for i in chips if i in totals]
    payment = state.payment_per_winner
    dynamic = isinstance(state, Dynamic)
    seats = state.dealt if dynamic else SEATS
    total = state.round.total if dynamic else WINNER_COUNT
    extras = (dict(dynamic165=state.facts(),assumption="Fixed lineup. An away nonholder pays if still away.")
              if dynamic else dict(bounds108=bounds(state,hero,rows,ref,details),
                                   stress99=diagnose(state,hero,rows,ref,details,ACQUISITION),
                                   assumption="Fixed future acquisition speeds until settlement. Neutral response odds."))
    return dict(method="sampled_main_pot" if enumerated_combos is None else "conditional_enumeration",
                samples=samples,enumerated_combos=enumerated_combos,hero=hero,bb=state.big_blind,
                holders=sorted(state.holders),nonholders=sorted(seats-state.holders),
                remaining=state.round.remaining if dynamic else WINNER_COUNT-len(state.holders),hero_holds=hero in state.holders,
                payment_per_winner=payment,payer_cost=total*payment,payer_swing=(total+1)*payment,
                speeds=list(ACQUISITION),reference=ref,rows=details,included_in_total=True,
                chip_lead=(common or chips)[0],total_lead=(common or totals)[0],
                chip_leads=chips,total_leads=totals,lead_changed=not common,
                criterion="neutral_ev_before_robust_policy", **extras)


def enumerated(state,hero,other,exact):
    """Use the closed heads-up solver's own weighted outcomes, without resampling."""
    rows = exact["actions"]
    plans = [(r["action"],r["target"]) for r in rows]
    fold,call = plans
    if fold[0]!="FOLD" or call[0]!="CALL":
        raise ValueError("Expected a closed fold/call comparison")
    probs = exact["outcomes"]
    outcomes = {p:[0.]*(1+len(SEATS)) for p in plans}
    outcomes[fold][other] = 1.
    outcomes[call][0] = probs["tie"]
    outcomes[call][hero] = probs["win"]
    outcomes[call][other] = probs["loss"]
    return summarize(state,hero,rows,plans,fold,outcomes,0,
                     enumerated_combos=exact["enumerated_combos"])
