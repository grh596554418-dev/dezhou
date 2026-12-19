"""Replayable offline hand records. Private cards never enter another actor's View."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json

from . import bots113, hand112, table111
from .g54.poker_math.settlement import simulation_rules
from .g54.poker_math.squid_round import SquidRound, PAYMENT_BB_PER_WINNER
from .g54.rules import RAKE_BASELINE
from .seat_rules import CLOCKWISE_SEATS


def _digest(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def menu(view):
    """Absolute street targets. A raise interval excludes the all-in endpoint."""
    choices = {}
    if view.due:
        choices["FOLD"] = [0,0]
    choices["CALL" if view.due else "CHECK"] = [view.call,view.call]
    if view.minimum is not None and view.minimum<view.ceiling:
        choices["RAISE" if view.high else "BET"] = [view.minimum,view.ceiling-1]
    if view.ceiling<=view.high or view.minimum is not None:
        choices["ALL_IN"] = [view.ceiling,view.ceiling]
    return choices


def _actions(views,events,held,left):
    counts = Counter()
    for seq,(v,event) in enumerate(zip(views,events,strict=True),1):
        seat = v.seat
        counts[seat] += 1
        paid = v.committed[seat-1]
        effective = {str(s):max(0,min(v.stack,v.committed[s-1]+v.stacks[s-1]-paid))
                     for s in v.active if s!=seat}
        # Only this actor's cards and the public prefix are visible here.
        # A history reference covers public moves 1..seq-1, never their private views.
        before = dict(hand=v.hand,board=v.board,position=v.position,pot=v.pot,stack=v.stack,
                      active=v.active,stacks=v.stacks,committed=v.committed,paid=paid,
                      effective=max(effective.values()),effective_vs=effective,high=v.high,due=v.due,
                      call=v.call,minimum=v.minimum,ceiling=v.ceiling,raises=v.raises,callers=v.callers,
                      facing=v.facing,last=v.last,public_prefix_length=len(v.history),menu=menu(v),
                      holders=held,squid_remaining=left)
        after = dict(stack=v.stack-event.paid,committed=paid+event.paid,pot=v.pot+event.paid,
                     active=[s for s in v.active if s!=seat or event.kind!="FOLD"])
        yield dict(seq=seq,seat_seq=counts[seat],seat=seat,street=v.street,before=before,
                   kind=event.kind,target=event.target,paid=event.paid,after=after)


def record(deal,result,views,returns,holders,dynamic):
    """Serialize only after the existing independent ledger has reconciled the hand."""
    seats = sorted(result.stacks)
    rules = dict(bb=deal.bb,sb=deal.ante,ante=deal.ante,button=deal.button,
                 sb_seat=deal.sb_seat,bb_seat=deal.bb_seat,positions=deal.positions,
                 target="street_total",forced=deal.forced,clockwise=CLOCKWISE_SEATS,
                 rake=dict(**asdict(simulation_rules()),rate_bps=RAKE_BASELINE["rate_bps"],cap=3*deal.bb))
    if dynamic is not None:
        seed,prior,slots = dynamic
        if (holders is not None or set(slots)!=set(seats) or set(slots.values())!=prior.seated
                or prior.bb!=deal.bb or prior.complete):
            raise ValueError("Invalid dynamic training round")
        rules.update(mode="dynamic",round=prior.as_dict(),players=slots)
        source = dict(seed=seed)
        current = prior.after_hand([slots[s] for s in result.main_winners])
        held = sorted(s for s in seats if slots[s] in prior.holders)
        left = prior.remaining
        awards = sorted(current.holders-prior.holders)
        later = sorted(current.holders)
        transfers = current.transfers
        by_seat = None if transfers is None else {s:transfers[slots[s]] for s in seats}
    else:
        source = dict(seed=deal.seed,hand=deal.hand)
        if holders is None:
            rules["mode"] = "cash"
            held = left = later = None
            awards = []
            transfers = by_seat = dict.fromkeys(seats,0)
        else:
            held = sorted(holders)
            prior = SquidRound(frozenset(held),deal.bb)
            if len(prior.holders)!=len(held) or prior.complete:
                raise ValueError("Invalid classic training round")
            rules["mode"] = "classic"
            left = len(seats)-1-len(held)
            current = prior.after_hand(prior.award_for_pot(set(result.main_winners)))
            awards = sorted(current.holders-prior.holders)
            later = sorted(current.holders)
            transfers = by_seat = current.transfers
    rules.update(holders=held,squid_remaining=left,
                 squid_bb_per_winner=PAYMENT_BB_PER_WINNER if held is not None else None)
    active = set(seats)-{e.seat for e in result.events if e.kind=="FOLD"}
    showdown = {s:deal.holes[s-1] for s in active} if len(active)>1 else {}
    # The book is open until the final fish. Never label a pending payment as zero.
    combined = None if by_seat is None else {s:result.net[s]+by_seat[s] for s in seats}
    settlement = dict(board=result.board,showdown=showdown,main_winners=result.main_winners,
                      pots=[asdict(p) for p in result.pots],rake=result.rake,refunds=result.refunds,
                      returns=returns,paid=result.paid,payouts=result.payouts,chips=result.net,
                      ending_stacks={s:result.stacks[s]+result.net[s] for s in seats},
                      awards=awards,holders_after=later,transfers=transfers,combined=combined,
                      round_pending=transfers is None)
    data = dict(schema=251,simulation_only=True,deal=source,seats=seats,stacks=result.stacks,
                rules=rules,actions=list(_actions(views,result.events,held,left)),settlement=settlement)
    # Normalize integer-keyed chip maps and tuples for a stable on-disk and in-memory schema.
    data = json.loads(json.dumps(data,allow_nan=False))
    return dict(data,sha256=_digest(data))


def simulate(seed,styles="balanced",*,hand=0,button=1,bb=6,stacks=None,holders=None):
    owners = None if holders is None else tuple(holders)
    deal = table111.deal(seed,hand,button=button,bb=bb)
    policy = bots113.build_policy(styles,seed=seed,hand=hand,holders=owners)
    return hand112.play(deal,policy,stacks=stacks,evidence251=True,holders251=owners).evidence251


def verify(evidence):
    """Regenerate the deal, replay each legal action and compare every field and settlement."""
    def report(status,reason="",count=0):
        return dict(status=status,reason=reason,actions=count)
    if not isinstance(evidence,dict):
        return report("incomplete","missing hand record")
    try:
        data = dict(evidence)
        seal = data.pop("sha256")
        rules,source,actions = data["rules"],data["deal"],data["actions"]
        if (not {"settlement","schema","seats","simulation_only","stacks"}<=data.keys()
                or not isinstance(data["settlement"],dict)
                or not {"board","showdown","main_winners","pots","rake","refunds","returns","paid",
                        "payouts","chips","ending_stacks","awards","holders_after","transfers",
                        "combined","round_pending"}<=data["settlement"].keys()
                or not isinstance(actions,list) or not all(isinstance(a,dict) and
                    {"before","after","kind","target","street","seat","paid","seq","seat_seq"}<=a.keys()
                    and isinstance(a["before"],dict) and isinstance(a["after"],dict)
                    and {"hand","board","position","pot","stack","active","stacks","committed","paid",
                         "effective","effective_vs","high","due","call","minimum","ceiling","raises","callers",
                         "facing","last","public_prefix_length","menu","holders","squid_remaining"}<=a["before"].keys()
                    and {"stack","committed","pot","active"}<=a["after"].keys()
                    for a in actions)):
            return report("incomplete","missing hand or action fields")
        if data["schema"]!=251 or not data["simulation_only"] or seal!=_digest(data):
            return report("invalid","hand checksum or schema")
        seed,bb,button = source["seed"],rules["bb"],rules["button"]
        stacks = {int(k):v for k,v in data["stacks"].items()}
        def choose(view):
            step=actions[len(view.history)]
            if (step["seat"],step["street"])!=(view.seat,view.street):
                raise ValueError("out of turn")
            return step["kind"],step["target"]
        if rules["mode"]=="dynamic":
            from .dynamic167 import _deal
            from .round162 import Round
            prior=Round.from_dict(rules["round"])
            slots={int(k):p for k,p in rules["players"].items()}
            deal=_deal(seed,slots,button,bb)
            result=hand112._play(deal,choose,tuple(sorted(slots)),stacks,evidence251=True,
                                 dynamic251=(seed,prior,slots))
        else:
            hand = source["hand"]
            first=CLOCKWISE_SEATS[(CLOCKWISE_SEATS.index(button)-hand)%9]
            deal=table111.deal(seed,hand,button=first,bb=bb)
            result=hand112.play(deal,choose,stacks=stacks,evidence251=True,holders251=rules["holders"])
        if result.evidence251["sha256"]!=seal:
            return report("invalid","replayed evidence differs")
        return report("verified",count=len(actions))
    except (KeyError,IndexError):
        return report("incomplete","missing evidence")
    except (ValueError,TypeError,ArithmeticError,AttributeError):
        return report("invalid","invalid hand, action or settlement")
