"""Rule-bound NLHE legal action derivation for reviewed offline histories."""
from .p1_engine import ActionLimits, DecisionStatus, Rejected
from .poker_math.ledger import STREETS
from ..seat_rules import blind_seats, rotate_after, reopened, raise_increment


def verify_profile(bound):
    profile = bound.provenance.get("legal_rule_profile") or {}
    if (profile.get("status")!="VERIFIED" or not profile.get("source")
            or profile.get("variant")!={6:"NLHE_3_6_3_CUMULATIVE",4:"NLHE_2_4_2_CUMULATIVE"}[bound.ledger.big_blind]
            or profile.get("short_open_rule")!="FULL_INCREMENT"
            or type(profile.get("fold_without_wager")) is not bool):
        raise Rejected(DecisionStatus.RULE_NOT_VERIFIED,"Rules","Missing reviewed NLHE action profile")
    order=profile.get("clockwise_dealt_seats",[])
    if (not isinstance(order,(tuple,list)) or any(type(s) is not int for s in order)
            or len(order)!=len(bound.ledger.dealt) or set(order)!=set(bound.ledger.dealt)
            or type(bound.state.dealer) is not int or bound.state.dealer not in order):
        raise Rejected(DecisionStatus.RULE_NOT_VERIFIED,"Rules","Missing verified clockwise seat order and dealer")
    return profile,order


def derive_limits(bound, *, closed_street=False, continuation=False):
    profile,order=verify_profile(bound)
    ledger=bound.ledger
    unit=ledger.big_blind
    if tuple(bound.provenance.get("blinds", (unit//2,unit)))!=(unit//2,unit):
        raise Rejected(DecisionStatus.RULE_NOT_VERIFIED,"Rules","Blind amounts disagree with ledger")
    start=dict(bound.snapshot.starting_stacks)
    active=set(start)
    bb=bound.provenance["big_blind"]
    sb=bound.provenance["small_blind"]
    button=bound.state.dealer
    def after(seat):
        return rotate_after(order,seat)
    if blind_seats(button,ledger.dealt,ring=order)!=(sb,bb):
        raise Rejected(DecisionStatus.ILLEGAL_ACTION,"Rules","Blind seats disagree with dealer order")
    def invalid(reason):
        raise Rejected(DecisionStatus.ILLEGAL_ACTION,"Rules",reason)
    def rights(seat):
        return reopened(seat,acted,high,last_full)
    def next_pending(ring,pending):
        return next((s for s in ring if s in pending),None)
    for street in STREETS[:STREETS.index(bound.state.street)+1]:
        committed=dict.fromkeys(order,0)
        acted={};high=0;last_full=unit
        ring=after(bb if street=="preflop" else button)
        pending={s for s in active if start[s]>0}
        for e in (x for x in ledger.entries if x.street==street):
            s=e.seat
            if e.kind in {"blind","ante","refund"}:
                start[s]+=e.amount if e.kind=="refund" else -e.amount
                if e.kind=="blind":
                    committed[s]+=e.amount
                    high=max(high,committed[s])
                if e.kind=="refund":committed[s]-=e.amount
                if start[s]==0:pending.discard(s)
                continue
            expected = next_pending(ring,pending)
            if committed[s]>=high and not any(q!=s and start[q]>0 for q in active):
                invalid("No voluntary action when remaining opponents are all-in and no chips due")
            if len(active)<2 or expected!=s or s not in active or start[s]<=0:
                invalid(f"{street}: expected seat {expected}, observed seat {s} ({e.kind}); pending {sorted(pending)}")
            if e.kind=="fold":
                if not profile["fold_without_wager"] and committed[s]==high:
                    invalid("Historical fold against no wager")
                active.remove(s)
            elif e.kind=="check":
                if committed[s]!=high:invalid("Historical check faces a wager")
            elif e.kind=="wager":
                target=committed[s]+e.amount
                if target>high:
                    if not rights(s) or not any(q!=s and start[q]>0 for q in active):
                        invalid("Historical raise is not reopened or has no funded opponent")
                    try:
                        last_full=raise_increment(high,target,last_full,committed[s]+start[s])
                    except ValueError as exc:
                        invalid(str(exc))
                    high=target
                    pending|={q for q in active if q!=s and start[q]>0 and committed[q]<high}
                elif target<high and e.amount!=start[s]:
                    invalid("Historical short call is not all-in")
                committed[s]=target;start[s]-=e.amount
            else:
                invalid("Unsupported historical ledger entry")
            acted[s]=high
            pending.discard(s);ring=after(s)
        funded={s for s in active if start[s]>0}
        if len(funded)<=1:
            pending={s for s in pending if committed[s]<high}
        if street!=bound.state.street and pending and len(active)>1:
            invalid(f"{street}: street advanced with pending seats {sorted(pending)}")
    seat=bound.hero_seat
    if closed_street:
        if len(active)>1 and pending:
            invalid("Street still has pending action")
        return None
    if next_pending(ring,pending)!=seat or len(active)<2:
        invalid("Hero is not the next pending actor")
    if start!=dict(bound.snapshot.remaining) or any(committed[s]!=bound.snapshot.street_contributions[s-1] for s in order):
        invalid("Action history disagrees with bound chip amounts")
    if continuation:
        return dict(order=tuple(ring), pending=pending, active=active, remaining=start,
                    committed=committed, acted=acted, high=high, last_full=last_full)
    stack=start[seat]; due=high-committed[seat]; ceiling=committed[seat]+stack
    allowed=(["FOLD"] if due or profile["fold_without_wager"] else [])+["CALL" if due else "CHECK"]
    can_raise=rights(seat) and any(q!=seat and start[q]>0 for q in active)
    minimum=high+last_full
    if can_raise and ceiling>=minimum:
        allowed.append("BET" if high==0 else "RAISE")
    if ceiling<=high or can_raise and ceiling>high:
        allowed.append("ALL_IN")
    return ActionLimits(profile["source"],tuple(allowed),minimum,ceiling)

