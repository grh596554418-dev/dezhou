"""Narrow ordering proofs for continuous capture; ledger legality still required."""
from .reveal208 import read, balances, chips, unchanged_reveal, _valid_row
from .seat_rules import after, blind_seats


def flop_boundary(samples):
    if not 4<=len(samples)<=8:
        return None
    _, first, left = samples[0]
    _, last, right = samples[-1]
    if (left.street!="preflop" or right.street!="flop" or left.pot!=right.pot
            or left.status!="ok" or right.status!="ok" or not left.dealer
            or not left.hero_cards or not left.contributions or not left.seats or not right.stacks
            or getattr(left,"all_in220",()) or getattr(right,"all_in220",())
            or any(j!=i+1 or not 0<b.capture_ns-a.capture_ns<2_000_000_000
                   for (i,a,_),(j,b,_) in zip(samples,samples[1:]))):
        return None
    # A single layout exclusion immediately after the explicit BB check
    # carries no chip evidence. Both sides must still prove full collection.
    _, blank, state = samples[1]
    if state.status=="table_layout_unconfirmed":
        labels = read(first,"hand.action_labels")
        dealt = {i for i,v in enumerate(left.seats,1) if v} | set(left.folded217)
        if (len(dealt)<2 or left.dealer not in dealt
                or blank.status!="table_layout_unconfirmed" or blank.source_id!=first.source_id
                or blank.calibration_id.rsplit(":",1)[0]!=first.calibration_id.rsplit(":",1)[0]
                or read(blank,"dealer")!=left.dealer or read(blank,"table_id")!=read(first,"table_id")
                or tuple(read(blank,f"hero.{i}") for i in (1,2))!=left.hero_cards
                or read(blank,"surface") not in (None,"table")
                or any(read(blank,k) for k in ("identity.room_change","hand.external_transfers",
                    "hand.settlement_banner","hand.squid_settlement_animation","hand.side_pot",
                    "hand.all_in","hero.to_act","hand.action_labels"))
                or any(read(blank,f"board.{i}") is not False for i in range(1,6))
                or chips(blank)!=(None,None,(None,)*9) or balances(blank)!=(None,)*9
                or any(read(blank,f"seat.{i}.bet_candidate") is not None for i in range(1,10))
                or not labels or len(labels)!=9 or labels[blind_seats(left.dealer,dealt)[1]-1]!="check"
                or any(n!=max(left.contributions) for i,n in enumerate(left.contributions,1)
                       if i not in left.folded217 and left.seats[i-1])
                or samples[2][2].status!="board_in_transition"
                or not unchanged_reveal((samples[0],*samples[2:]))):
            return None
        return "closed_preflop_blank_layout242"

    # A directly observed first-position check between board confirmation
    # frames remains an actual check event in the parser, never synthesized.
    _, turn, pending = samples[-2]
    labels = read(last,"hand.action_labels")
    prior = read(turn,"hand.action_labels")
    live = {i for i,v in enumerate(left.seats,1) if v and i not in left.folded217}
    if (pending.status!="awaiting_confirmation" or not _valid_row(turn,pending)
            or read(turn,"hero.to_act") is not True or read(last,"hero.to_act") is not False
            or not labels or len(labels)!=9 or labels[0]!="check" or not prior or len(prior)!=9
            or prior[0] is not None or prior[1:]!=labels[1:]
            or 1 not in live or left.dealer not in range(1,10)
            or after(left.dealer,live)[0]!=1
            or turn.source_id!=last.source_id or turn.calibration_id!=last.calibration_id
            or any(read(turn,k)!=read(last,k) for k in ("table_id","dealer","hero.1","hero.2",
                   *(f"board.{i}" for i in range(1,6))))
            or chips(turn)!=(left.pot,left.pot,(0,)*9)
            or any(balances(turn)[i-1]!=right.stacks[i-1] for i in live)
            or not unchanged_reveal((*samples[:-2],samples[-1]))):
        return None
    return "observed_first_check242"


def final_raise_fold(rows,events,ties,state,positions):
    """Order only an adjacent raise/fold before the already-funded hero responds."""
    if len(rows)<2 or getattr(state,"hero_to_act",None) is not True or state.street=="preflop":
        return events,ties
    prev,now = rows[-2:]
    if any(not {"identity230","epochs230","exclude230","folded217","all_in220","ttl_ns",
                "capture_ns","board","collected","action_labels","stack_candidates","pot",
                "contributions","frame","street"}<=r.keys()
           or r["street"]!=state.street or type(r["collected"]) is not int
           or any(len(r[k] or ())!=9 for k in ("action_labels","contributions","stack_candidates"))
           for r in (prev,now)):
        return events,ties
    if ties!={now["frame"]} or len(events)<3:
        return events,ties
    last = events[-3]
    pair = {e["kind"]:e for e in events[-2:]}
    if (set(pair)!={"raise","fold"} or last["frame"]>=now["frame"]
            or last["street"]!=state.street or last["kind"]!="call"
            or any(e["street"]!=state.street or e["frame"]!=now["frame"]
                   for e in pair.values())
            or now["frame"]!=prev["frame"]+1 or prev["board"]!=now["board"]
            or now["identity230"]!=prev["identity230"] or now["epochs230"]!=prev["epochs230"]
            or not 0<now["capture_ns"]-prev["capture_ns"]<now["ttl_ns"]
            or any(r["exclude230"] or r["all_in220"] or not r["contributions"]
                   or not r["action_labels"] or not r["stack_candidates"] for r in (prev,now))):
        return events,ties
    raiser, folder = pair["raise"]["seat"], pair["fold"]["seat"]
    live = set(positions)-set(prev["folded217"])
    before,paid = prev["contributions"],now["contributions"]
    if (last["seat"] not in live or len(live)<4
            or list(after(last["seat"],live))[:3]!=[raiser,folder,1]
            or set(now["folded217"])!=set(prev["folded217"])|{folder}
            or {i for i,(a,b) in enumerate(zip(prev["action_labels"],now["action_labels"]),1)
                if b and a!=b}!={raiser,folder}
            or now["action_labels"][raiser-1]!="raise" or now["action_labels"][folder-1]!="fold"
            or before[0]!=max(before) or before[0]<=0 or paid[raiser-1]<=before[0]
            or before[folder-1]>=max(before) or pair["raise"]["amount"]!=paid[raiser-1]
            or pair["fold"].get("amount")!=0 or prev["collected"]!=now["collected"]
            or any(r["pot"]!=r["collected"]+sum(r["contributions"]) for r in (prev,now))):
        return events,ties
    for i,(a,b) in enumerate(zip(before,paid),1):
        if i!=raiser and a!=b:
            return events,ties
        if i in live:
            x,y = prev["stack_candidates"][i-1],now["stack_candidates"][i-1]
            if type(x) is not int or type(y) is not int or y<=0 or x-y!=b-a:
                return events,ties
    return list(events[:-2])+[dict(pair[k],basis=pair[k]["basis"]+"+adjacent_raise_fold242")
                                for k in ("raise","fold")],set()
