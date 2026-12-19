"""Reconstruct recorded action sightings across cuts without editing source records."""
from itertools import groupby

from ..history.reviewed import STREETS, PLAYER_SEATS, KINDS
from ..poker_math.settlement import capped_fee, layer_pots
from ..replay_actions import observed_route
from ..replay_settlement import settlement_candidates
from ..seat_rules import after, blind_seats
from . import delay265


def amount(n):
    return type(n) is int and n >= 0


def money(row):
    paid = row.get("contributions")
    return (amount(row.get("pot")) and paid and len(paid) == 9
            and all(map(amount, paid)) and sum(paid) <= row["pot"])


def prepare(rows, dealer, blinds=None):
    """Require uniquely identified positions and forced amounts, even for a late start."""
    if not rows or rows[0]["street"] != "preflop":
        raise ValueError("缺少翻前开局")
    row = next((r for r in rows if r["street"] == "preflop" and money(r)), None)
    if not row:
        raise ValueError("开局投入或底池缺失")
    paid, pot = row["contributions"], row["pot"]
    possible = []
    for unit in (2, 3):
        if blinds and list(blinds) != [unit, 2*unit]:
            continue
        count, rest = divmod(pot-sum(paid), unit)
        if rest or not 2 <= count <= 9:
            continue
        absent = set()
        if count < 9:
            for s in PLAYER_SEATS:
                # Don't confuse a live short stack or an uncalled blind with an empty seat.
                stacks = [r["stack_candidates"][s-1] for r in rows if r.get("stack_candidates")
                          and r["stack_candidates"][s-1] is not None]
                if (len(stacks) >= 2 and all(x == 0 for x in stacks)
                        and not any((money(r) and r["contributions"][s-1]) or
                                    (r.get("action_labels") and r["action_labels"][s-1]) for r in rows)):
                    absent.add(s)
        dealt = PLAYER_SEATS-absent
        if len(dealt) != count or dealer not in dealt:
            continue
        sb, bb = blind_seats(dealer, dealt)
        if paid[sb-1] == unit and paid[bb-1] == 2*unit and max(paid) == 2*unit:
            possible.append((unit, sorted(dealt), sb, bb))
    if len(possible) != 1:
        raise ValueError(f"第{row['frame']}帧 底池{pot}，前注、盲注和参局席无法唯一还原")
    unit, dealt, sb, bb = possible[0]
    expected = [0]*9
    expected[sb-1], expected[bb-1] = unit, 2*unit
    prefix = []
    for seat in after(bb, dealt):
        label = (row.get("action_labels") or [None]*9)[seat-1]
        if label == "fold" and paid[seat-1] == expected[seat-1]:
            prefix.append((seat, "fold", 0))
        elif label == "call" and paid[seat-1] == 2*unit and seat not in (sb,bb):
            expected[seat-1] = paid[seat-1]
            prefix.append((seat, "call", 2*unit))
        else:
            break
    if list(paid) != expected:
        raise ValueError(f"第{row['frame']}帧 已投入无法还原至唯一行动顺序")
    before = [None if s in dealt else 0 for s in range(1,10)]
    stack_frames = {}
    for seat in dealt:
        votes = {}
        for r in rows:
            if r["street"] != "preflop":
                break
            if not money(r) or not r.get("stack_candidates"):
                continue
            bets = r["contributions"]
            if sum(bets)+unit*len(dealt) != r["pot"]:
                continue
            stack = r["stack_candidates"][seat-1]
            if amount(stack):
                votes.setdefault(stack+bets[seat-1]+unit, []).append(r["frame"])
        # Require an independently repeated reading. An isolated low-confidence
        # digit does not veto it, but a second repeated value always does.
        stable = [n for n, frames in votes.items() if len(set(frames)) >= 2]
        if len(stable) == 1:
            before[seat-1] = stable[0]
            stack_frames[str(seat)] = votes[stable[0]][:2]
    return dict(unit=unit, dealt=dealt, sb=sb, bb=bb, prefix=prefix,
                stacks=before, opening=row["frame"], stack_frames=stack_frames)


def rebuild(rows, dealer, info):
    """One ordered sample stream. An old fragment's parsed action list is never appended."""
    board = []
    for row in rows:
        cards = row.get("board")
        if cards is None:
            continue
        if (len(cards) not in (0, 3, 4, 5) or list(cards[:len(board)]) != board
                or STREETS[max(0, len(cards)-2)] != row["street"]):
            raise ValueError(f"第{row['frame']}帧 跨街公共牌不一致")
        board = list(cards)
    route = observed_route(rows, dealer, dealt=info["dealt"])
    events = route["actions"]
    unit = info["unit"]
    if not events or events[0]["kind"] != "blind":
        if any(e["frame"] < info["opening"] for e in events):
            raise ValueError("翻前首次可核实投入晚于已观测行动")
        prefix = [(info["sb"], "blind", unit), (info["bb"], "blind", 2*unit)] + info["prefix"]
        events[:0] = [dict(seat=s,kind=k,amount=n,street="preflop",frame=info["opening"],
                           basis="posted_and_visible_prefix262") for s,k,n in prefix]
    # Use the legal circular action order for simultaneous folds. Do not reorder
    # a bet or a raise. The final ledger must independently reproduce this prefix.
    ordered, active = [], set(info["dealt"])
    for frame, group in groupby(events,key=lambda e:e["frame"]):
        batch = list(group)
        if (frame in route["unordered_frames"] and ordered and
                all(e["kind"] == "fold" and e["street"] == ordered[-1]["street"] for e in batch)):
            seats = after(ordered[-1]["seat"], active)[:len(batch)]
            if len(set(seats)) == len(batch) and set(seats) == {e["seat"] for e in batch}:
                batch = [dict(e,basis="same_frame_seat_order262") for e in
                         sorted(batch,key=lambda e:seats.index(e["seat"]))]
                route["unordered_frames"].remove(frame)
        ordered.extend(batch)
        active.difference_update(e["seat"] for e in batch if e["kind"]=="fold")
    _debits(rows,ordered)
    ordered=[delay265.resolve(rows,e) for e in ordered]
    _blind_round(rows,ordered,info)
    _collection(rows,ordered)
    route["actions"] = _close(rows, ordered, info, dealer)
    return route


def _collection(rows,events):
    """Cross-check a disappearing call with the next street's first paid bet.

    An implausibly tiny pot in the transitional animation is not evidence.
    Require the full displayed amount *before* collection and recover it
    independently from two later stack-and-bet snapshots.
    """
    for i,(end,start) in enumerate(zip(rows,rows[1:])):
        if (end["street"]==start["street"] or end.get("contributions") is not None or
                not amount(end.get("pot_display_candidate")) or not end.get("stack_candidates")):
            continue
        previous=next((r for r in reversed(rows[:i]) if r["street"]==end["street"] and money(r)),None)
        if not previous or not previous.get("stack_candidates"):
            continue
        bets=previous["contributions"]
        settled=end["pot_display_candidate"]
        delta=settled-previous["pot"]
        old,now=previous["stack_candidates"],end["stack_candidates"]
        if delta<=0 or not all(map(amount,old+now)):
            continue
        diff=[s for s in range(1,10) if old[s-1]!=now[s-1]]
        if len(diff)!=1:
            continue
        seat=diff[0]
        if not (old[seat-1]-now[seat-1]==delta==max(bets)-bets[seat-1] and now[seat-1]>0):
            continue
        moves=[e for e in events if e["street"]==start["street"] and e["kind"]=="bet"]
        if len(moves)!=1 or moves[0]["amount"] is not None:
            continue
        event=moves[0]
        actor=event["seat"]
        proof=[]
        for r in rows[i+1:]:
            if r["street"]!=start["street"]:
                break
            if not money(r) or not r.get("stack_candidates") or r["frame"]<event["frame"]:
                continue
            cost=r["contributions"][actor-1]
            expected=now.copy()
            expected[actor-1]-=cost
            if (cost and sum(r["contributions"])==cost and r["pot"]==settled+cost and
                    r["stack_candidates"]==expected):
                proof.append((r["frame"],cost))
        if len(proof)<2 or len({n for _,n in proof})!=1:
            continue
        event.update(amount=proof[0][1],street_total=proof[0][1],money_frame=proof[0][0],
                     basis="bet_after_collection262",stack_frames=[f for f,_ in proof[:2]])
        events.append(dict(kind="call",street=end["street"],seat=seat,amount=delta,frame=end["frame"],
                           basis="collected_and_paid_stacks262",displayed=settled,
                           money_frame=end["frame"],prior_money_frame=previous["frame"]))
        events.sort(key=lambda e:e["frame"])


def _debits(rows,events):
    """Join delayed bet amounts and direct single-seat calls to their chips."""
    for street,group in groupby(rows,key=lambda r:r["street"]):
        valid=[r for r in group if money(r) and r.get("stack_candidates")]
        for index,new in enumerate(valid[1:],1):
            old=valid[index-1]
            paid,updated=old["contributions"],new["contributions"]
            changes=[s for s,(a,b) in enumerate(zip(paid,updated),1) if a!=b]
            delta=new["pot"]-old["pot"]
            if len(changes)!=1 or delta<=0:
                continue
            seat=changes[0]
            value=updated[seat-1]
            if value-paid[seat-1]!=delta:
                continue
            stack=new["stack_candidates"][seat-1]
            witness=None
            if stack is None and value<max(paid):
                zeros=[r["frame"] for r in rows if r["frame"]>new["frame"] and
                       r.get("pot_display_candidate")==new["pot"] and r.get("stack_candidates")
                       and r["stack_candidates"][seat-1]==0]
                if len(zeros)>=2:
                    stack,witness=0,zeros[:2]
            if not amount(stack):
                continue
            start=next((r for r in reversed(valid[max(0,index-3):index])
                        if r["contributions"]==paid and r["pot"]==old["pot"] and
                        r["stack_candidates"][seat-1]==stack+delta),None)
            if not start:
                continue
            seen=[e for e in events if e["street"]==street and e["seat"]==seat]
            if any(e.get("money_frame")==new["frame"] for e in seen):
                continue
            labels=[e for e in seen if e["kind"]=="bet" and e["amount"] is None and
                    start["frame"]<=e["frame"]<=new["frame"]]
            if len(labels)==1 and not any(paid):
                labels[0].update(amount=delta,money_frame=new["frame"],prior_money_frame=start["frame"],
                                 street_total=value,basis="delayed_bet_stack_and_pot262")
            elif value==max(paid) and stack>0 and not any(
                    start["frame"]<=e["frame"]<=new["frame"] and e["kind"]!="blind" for e in seen):
                events.append(dict(street=street,kind="call",seat=seat,amount=delta,street_total=value,
                                   frame=new["frame"],money_frame=new["frame"],
                                   prior_money_frame=start["frame"],basis="sole_call_debit262"))
            elif (stack==0 and value!=max(paid)>0 and not any(
                    start["frame"]<=e["frame"]<=new["frame"] for e in seen)):
                raising=value>max(paid)
                events.append(dict(street=street,kind="raise" if raising else "call",
                                   seat=seat,amount=value if raising else delta,zero_frames=witness,
                                   frame=new["frame"],money_frame=new["frame"],
                                   prior_money_frame=start["frame"],basis="sole_allin_debit262"))
    events.sort(key=lambda e:e["frame"])


def _blind_round(rows,events,info):
    """A player passed by the next action cannot check facing a live blind."""
    ring=after(info["bb"],info["dealt"])
    pos=2
    for seat in ring:
        if pos>=len(events) or events[pos]["street"]!="preflop":
            return
        event=events[pos]
        if seat==event["seat"]:
            pos+=1
            continue
        if seat==info["bb"] or event["seat"] not in ring[ring.index(seat)+1:]:
            return
        stack=info["stacks"][seat-1]
        blind=info["unit"] if seat==info["sb"] else 0
        if not amount(stack) or stack<=blind+info["unit"]:
            return
        later=[e for e in events[pos:] if e["seat"]==seat]
        if any(e["kind"]!="fold" for e in later):
            return
        proof=[r["frame"] for r in rows if r["frame"]>=event["frame"] and
               r.get("stack_candidates") and r["stack_candidates"][seat-1]==stack-info["unit"]-blind]
        if len(proof)<2 or any(money(r) and r["street"]=="preflop" and
                              r["contributions"][seat-1]>blind for r in rows):
            return
        for e in later:
            events.remove(e)
        events.insert(pos,dict(street="preflop",kind="fold",seat=seat,amount=0,
                               frame=event["frame"],stack_frames=proof[:2],
                               delayed_frames=[e["frame"] for e in later],
                               basis="unmatched_blind_and_next_action262"))
        pos+=1


def _close(rows, events, info, dealer):
    """Retain only an unambiguous call/fold at collection.

    If exactly one seat still owes chips, a street transition and unchanged
    settled pot can prove a delayed fold. A call needs the seat's debit and
    the same increase in the pot. No check is filled from an absent label.
    """
    result = []
    active = set(info["dealt"])
    for street, group in groupby(events, key=lambda e:e["street"]):
        items = list(group)
        for e in items:
            result.append(e)
            if e["kind"]=="fold":
                active.discard(e["seat"])
        if street == "river" or any(e["amount"] is None for e in items):
            continue
        tail = [r for r in rows if r["street"]==street and money(r) and
                r["frame"]>=items[-1]["frame"] and any(r["contributions"])]
        nxt = next((r for r in rows if r["street"]==STREETS[STREETS.index(street)+1]
                    and money(r) and not any(r["contributions"])), None)
        if not tail or not nxt:
            continue
        last = tail[-1]
        paid = last["contributions"]
        missing = [s for s in active if paid[s-1]<max(paid)]
        if len(missing)!=1 or missing != after(items[-1]["seat"],active)[:1]:
            continue
        seat = missing[0]
        if not all(r.get("stack_candidates") for r in (last,nxt)):
            continue
        left,right = (r["stack_candidates"][seat-1] for r in (last,nxt))
        if not amount(left) or not amount(right) or not right:
            continue
        delta = max(paid)-paid[seat-1]
        if left-right==nxt["pot"]-last["pot"]==delta:
            kind = "call"
        elif (left==right and nxt["pot"]==last["pot"] and
              (nxt.get("action_labels") or [None]*9)[seat-1]=="fold"):
            delayed = next((e for e in events if e["frame"]==nxt["frame"]
                            and e["kind"]=="fold" and e["seat"]==seat), None)
            if not delayed:
                continue
            delayed["carried262"]=True
            kind = "fold"
            active.discard(seat)
            delta = 0
        else:
            continue
        result.append(dict(frame=nxt["frame"],seat=seat,kind=kind,street=street,amount=delta,
                           basis="closing_stack_and_pot262",prior_money_frame=last["frame"]))
    return [e for e in result if not e.get("carried262")]


def derive(rows, dealer, route, info):
    """Validate only complete routes. Never use future bankroll to invent missing wagers."""
    if route["unordered_frames"]:
        raise ValueError(f"第{route['unordered_frames'][0]}帧 多人行动顺序未核实")
    for e in route["actions"]:
        if not amount(e.get("amount")):
            raise ValueError(f"第{e['frame']}帧 {e['street']} {e['seat']}号位 {e['kind']} 金额缺失")
    collected={e["frame"]:e["displayed"] for e in route["actions"]
               if e["basis"]=="collected_and_paid_stacks262"}
    ledger_rows=[dict(r,pot=collected[r["frame"]]) if r["frame"] in collected else r for r in rows]
    if info["prefix"]:
        # The ante is the collected portion. For a late start pass only the
        # forced portion to the original blind-opening calculator. Keep the
        # real first observation in the evidence stream for pot checks.
        opened=next(r for r in rows if r["frame"]==info["opening"])
        posted=opened["pot"]-sum(n for _,_,n in info["prefix"])
        if posted!=(len(info["dealt"])+3)*info["unit"]:
            raise ValueError("已见翻前行动与底池不一致")
        ledger_rows=[dict(frame=opened["frame"],street="preflop",pot=posted),*ledger_rows]
    window = dict(table=[None,dealer], observations=ledger_rows,
                  street_order=list(dict.fromkeys(r["street"] for r in rows)))
    candidates = settlement_candidates(window,route)
    candidates = [c for c in candidates if sorted(PLAYER_SEATS-set(c["undealt"])) == info["dealt"]]
    if not candidates and any(e["basis"]=="sole_allin_debit262" for e in route["actions"]):
        candidates=_all_in(rows,dealer,route,info)
    if not candidates:
        last = route["actions"][-1]
        raise ValueError(f"第{last['frame']}帧 {last['street']} {last['seat']}号位之后行动或底池未闭合")
    inferred = [i for i,e in enumerate(route["actions"], 1)
                if e["basis"] not in ("action_text","button_and_posted_blinds")]
    for hand in candidates:
        hand["inferred_actions"] = inferred
    return candidates


def _all_in(rows,dealer,route,info):
    """Replay short calls/raises with actual stacks. Limit this path to one payee."""
    from . import settlement262
    small=info["unit"]
    board=rows[-1]["board"]
    if not board or len(board)!=5:
        return []
    stacks={s:info["stacks"][s-1] for s in info["dealt"]}
    if not all(map(amount,stacks.values())):
        return []
    streets=[]
    codes={k:c for c,k in KINDS.items()}
    for street in STREETS:
        streets.append(" ".join(f"{e['seat']}{codes[e['kind']]}{e['amount'] or ''}"
                                for e in route["actions"] if e["street"]==street))
    hand=dict(button=dealer,blinds=[small,2*small],ante=small,
              undealt=sorted(PLAYER_SEATS-set(stacks)),board=board,streets=streets,showdown=True)
    ledger,actions,refunds,allins=settlement262._route(hand,stacks,small,2*small)
    if len(ledger.active)<2 or not allins:
        return []
    total=len(stacks)*small
    for street in STREETS:
        total+=sum(a["amount"] for a in actions if a["street"]==street)
        if not any(r["street"]==street and r.get("pot_display_candidate")==total for r in rows):
            raise ValueError(f"{street} 全下筹码与底池未核实")
    bets=ledger.balances("blind","wager")
    for seat,value in refunds:
        bets[seat]-=value
    pots=layer_pots(ledger.balances("ante"),bets,set(ledger.active),merge=True)
    pot=sum(p.gross for p in pots)
    payout=pot-capped_fee(pot,2*small,"floor")
    return [dict(hand,pot=pot,payout=payout,winner=s,net=payout-small-bets[s],
                 gross_pots=[p.gross for p in pots],pot_winners=[s]*len(pots),
                 refund=total-pot) for s in ledger.active if all(s in p.eligible for p in pots)]
