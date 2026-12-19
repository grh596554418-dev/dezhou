"""Offline nine-seat NLHE. Bets and calls use absolute street targets."""
from dataclasses import dataclass, replace

from .g54.poker_math.hand_masks import mask_rank
from .g54.poker_math.ledger import Action, STREETS, build_ledger, drop_refund
from .g54.poker_math.settlement import layer_pots, pot_winners, simulation_rules, split_payout, take_rake
from .seat_rules import CLOCKWISE_SEATS, raise_increment, reopened, rotate_after
from .table111 import Deal, Public, SEATS


@dataclass(frozen=True, slots=True)
class Event:
    street: str
    seat: int
    kind: str
    target: int
    due: int
    pot: int
    position: str
    paid: int
    high: int
    minimum: int | None
    ceiling: int


@dataclass(frozen=True, slots=True)
class View(Public):
    due: int
    call: int
    minimum: int | None
    ceiling: int
    stack: int
    pot: int
    active: tuple
    callers: int
    raises: int
    last: bool
    facing: tuple | None
    history: tuple
    stacks: tuple
    committed: tuple
    high: int


@dataclass(frozen=True, slots=True)
class Result:
    net: dict
    rake: int
    main_winners: tuple
    pots: tuple
    events: tuple
    board: tuple
    refunds: dict
    stacks: dict
    paid: dict
    payouts: dict
    evidence251: dict | None = None


def _decision(v,move):
    if (not isinstance(move,(tuple,list)) or len(move)!=2 or
            type(move[0]) is not str or type(move[1]) is not int):
        raise ValueError("Policy must return (kind, integer street target)")
    kind,target = move
    if kind=="FOLD":
        valid = v.due and target==0
    elif kind in ("CALL","CHECK"):
        valid = kind==("CALL" if v.due else "CHECK") and target==v.call
    elif kind=="ALL_IN":
        valid = target==v.ceiling and (v.ceiling<=v.high or v.minimum is not None)
    elif kind in ("BET","RAISE"):
        valid = (kind==("BET" if v.high==0 else "RAISE") and v.minimum is not None
                 and v.minimum<=target<v.ceiling)
    else:
        valid = False
    if not valid:
        raise ValueError(f"Illegal {v.street} action for seat {v.seat}: {kind} {target}")
    return kind,target


def play(deal, policy, *, stacks=None, evidence251=False, holders251=None):
    """Full forced bets required. No raise-count truncation or fallback moves.

    The callable receives a fresh immutable View and no seed. Public history
    excludes forced payments; those follow from button and big blind.
    """
    if not isinstance(deal,Deal) or not callable(policy):
        raise ValueError("Expected a deal and policy")
    return _play(deal, policy, SEATS, stacks, evidence251=evidence251, holders251=holders251)


def _play(deal, policy, dealt, stacks, *, evidence251=False, holders251=None, dynamic251=None):
    # Use actual dealt seats for all chips and actions. Only the public
    # physical-seat arrays remain nine slots wide.
    start = dict.fromkeys(dealt,100*deal.bb) if stacks is None else dict(stacks)
    if set(start)!=set(dealt) or any(type(s) is not int for s in start):
        raise ValueError("Expected one starting stack per dealt seat")
    forced = deal.forced
    if any(type(start[s]) is not int or start[s]<forced[s-1] for s in dealt):
        raise ValueError("Stacks must cover forced bets")
    sb,bb_seat = deal.sb_seat,deal.bb_seat
    remaining = {s:start[s]-forced[s-1] for s in dealt}
    active = set(dealt)
    refunds = dict.fromkeys(dealt,0)
    positions = deal.positions
    ring = [s for s in rotate_after(CLOCKWISE_SEATS,deal.button) if s in dealt]
    events = []
    views, returns = [], []
    pot = sum(forced)
    for street,count in zip(STREETS,(0,3,4,5)):
        board = deal.board[:count]
        committed = dict.fromkeys(dealt,0)
        high = 0
        order = ring
        if not count:
            committed[sb],committed[bb_seat] = deal.ante,deal.bb
            high = deal.bb
            order = rotate_after(ring,bb_seat)
        pending = {s for s in active if remaining[s]}
        acted = {}
        facing = None
        increment = deal.bb
        raises = callers = cursor = 0
        while pending and len(active)>1:
            funded = sum(remaining[s]>0 for s in active)
            if funded<2:
                pending = {s for s in pending if committed[s]<high}
                if not pending:
                    break
            while order[cursor%len(order)] not in pending:
                cursor += 1
            s = order[cursor%len(order)]
            cursor += 1
            ceiling = committed[s]+remaining[s]
            call = min(high,ceiling)
            due = call-committed[s]
            minimum = None
            if funded>1 and ceiling>high and reopened(s,acted,high,increment):
                minimum = min(ceiling,high+increment)
            v = View(s,deal.holes[s-1],board,street,positions[s-1],deal.button,deal.bb,deal.ante,
                     due,call,minimum,ceiling,remaining[s],pot,tuple(sorted(active)),
                     callers,raises,len(pending)==1,facing,tuple(events),
                     tuple(remaining.get(k,0) for k in SEATS),
                     tuple(committed.get(k,0) for k in SEATS),high)
            if evidence251:
                views.append(v)
            kind,target = _decision(v,policy(v))
            paid = 0 if kind=="FOLD" else target-committed[s]
            events.append(Event(street,s,kind,target,due,pot,positions[s-1],paid,high,minimum,ceiling))
            if kind=="FOLD":
                active.remove(s)
            else:
                remaining[s] -= paid
                committed[s] = target
                if target>high:
                    facing = (target-high,pot,s)
                    increment = raise_increment(high,target,increment,ceiling)
                    high = target
                    raises += 1
                    callers = 0
                    pending = {k for k in active if remaining[k]}
                elif due:
                    callers += 1
                pot += paid
            acted[s] = high
            pending.discard(s)
        owner,back = drop_refund(committed,active)
        remaining[owner] += back
        refunds[owner] += back
        pot -= back
        if evidence251 and back:
            returns.append(dict(street=street,seat=owner,amount=back,after_seq=len(events),pot=pot))
        if len(active)==1:
            break

    # Independently reconstruct every debit and return using the project's
    # official street ledger. Rank only seats still contesting the showdown.
    actions = [Action(e.street,e.seat,e.kind.lower()) if e.kind in ("CHECK","FOLD")
               else Action(e.street,e.seat,"wager",e.paid,"incremental") for e in events]
    ledger = build_ledger(start,sb,bb_seat,actions,closed=True,big_blind=deal.bb)
    paid = {s:start[s]-remaining[s] for s in dealt}
    wagers = ledger.balances("blind","wager")
    for s in dealt:
        wagers[s] -= refunds[s]
    if (not ledger.closed or set(ledger.active)!=active or ledger.balances("refund")!=refunds
            or any(wagers[s]+deal.ante!=paid[s] for s in dealt) or sum(paid.values())!=pot):
        raise ArithmeticError("Street ledger failed to reconcile")
    pots = layer_pots(ledger.balances("ante"),wagers,active,merge=True)
    rake,fees = take_rake(pots,board,simulation_rules(),[],big_blind=deal.bb)
    ranks = {s:mask_rank(board+deal.holes[s-1]) for s in active} if len(active)>1 else {}
    settled = []
    payouts = dict.fromkeys(dealt,0)
    for layer,fee in zip(pots,fees,strict=True):
        winners = pot_winners(layer,ranks)
        awards = split_payout(layer.gross,fee,winners,deal.button,clockwise_order=ring)
        for s,amount in awards:
            payouts[s] += amount
        settled.append(replace(layer,rake=fee,winners=winners,payouts=awards))
    net = {s:payouts[s]-paid[s] for s in dealt}
    if sum(net.values())!=-rake or sum(p.gross for p in settled)!=pot:
        raise ArithmeticError("Pot settlement does not conserve chips")
    result = Result(net,rake,settled[0].winners,tuple(settled),tuple(events),board,refunds,start,paid,payouts)
    if evidence251:
        from .evidence251 import record
        result = replace(result,evidence251=record(deal,result,views,returns,holders251,dynamic251))
    return result
