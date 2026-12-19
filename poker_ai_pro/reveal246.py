"""Independent card verification can complete a directly witnessed deal."""
from .reveal208 import read, chips, balances, _valid_row
from .seat_rules import after
from .offline_review.ranges import RouteAction


def completed(previous, current, context, board, ttl):
    if not previous or not context or not context.hero:
        return False
    proof = current.fields.get("board.verified246")
    if (not proof or not .9<=proof.confidence<=1 or proof.reason!="independent_rank_suit246"
            or proof.value!=board or len(set(board+context.hero))!=len(board)+2
            or not 0<current.capture_ns-previous.capture_ns<ttl
            or current.frame_id==previous.frame_id or current.source_id!=previous.source_id
            or current.calibration_id!=previous.calibration_id
            or any(not _valid_row(o,None) or read(o,"dealer")!=context.dealer
                   or read(o,"table_id")!=context.table[0] or read(o,"hand.settlement_banner") is not False
                   or tuple(read(o,f"hero.{j}") for j in (1,2))!=context.hero for o in (previous,current))):
        return False
    slots=tuple(read(previous,f"board.{i}") for i in range(1,6))
    if not context.board and len(board)==3:
        if (read(current,"hero.to_act") is not True or slots!=(board[0],False,False,False,False)
                or read(previous,"hero.to_act") is True):
            return False
    elif len(context.board)==4 and len(board)==5:
        if (context.board!=board[:4] or slots!=context.board+(None,)
                or not previous.fields.get("board.5")
                or previous.fields["board.5"].reason!="covered_or_animating"
                or read(current,"hero.to_act") is not False):
            return False
    else:
        return False
    pot=read(current,"pot.total")
    return (type(pot) is int and pot>0 and chips(previous)==chips(current)==(pot,pot,(0,)*9)
            and all(read(current,f"board.{i}")==v and current.fields[f"board.{i}"].confidence>=.88
                    for i,v in enumerate(board+(False,)*(5-len(board)),1))
            and balances(previous)[0]==balances(current)[0] and type(balances(current)[0]) is int)


def closing_check(rows, new, active, paid, route, dealer):
    """Only the last actor, hero, had an unpriced option before the river."""
    order=after(dealer,active)
    checks=[a for a in route if a.street=="turn"]
    if (len(rows)<2 or not checks or not order or order[-1]!=1
            or [(e.seat,e.kind) for e in checks]!=[(s,"check") for s in order[:-1]]
            or any(paid) or new["street"]!="river" or not new.get("verified246")):
        return None
    prior, last=rows[-2:]
    if (prior.get("hero246") is not True or last.get("hero246") is True
            or last["frame"]!=prior["frame"]+1 or new["frame"]!=last["frame"]+2
            or any(r["pot"]!=new["pot"] or r["collected"]!=new["pot"] or any(r["contributions"])
                   or r.get("all_in220") or r.get("exclude230") or r.get("epochs230")!=new.get("epochs230")
                   or not r.get("action_labels") or any(r["action_labels"][s-1] not in (None,"check") for s in active)
                   or not r.get("stack_candidates") or any(type(r["stack_candidates"][s-1]) is not int
                       or r["stack_candidates"][s-1]<=0
                       or r["stack_candidates"][s-1]!=new["stack_candidates"][s-1] for s in active)
                   for r in (prior,last,new))):
        return None
    return RouteAction("turn",1,"check",None,last["pot"],
                       f'{prior["frame"]}:{new["frame"]}:closed_free_option246')
