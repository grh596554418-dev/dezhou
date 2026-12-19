"""An isolated malformed chip reading can be excluded, never rewritten."""
from .reveal208 import read, balances, chips, confirmed, _valid_row

MONEY_GAP = "本帧底池与归集额及各席下注不符"


def _inactive220(samples, left):
    """Freeze only the seats already retired before the malformed frame."""
    folded = set(getattr(left,"folded217",()))
    proof = getattr(samples[1][2],"prior_folds220",())
    if proof and proof[0] == left.evidence:
        folded.update(proof[1])
    all_in = set(getattr(left,"all_in220",()))
    empty = {i for i in range(1,10) if i not in folded and left.seats[i-1] is False
             and left.contributions[i-1] == 0 and all(
                 read(o,f"seat.{i}.occupied") is False and read(o,f"seat.{i}.bet") == 0
                 for _,o,_ in samples)}
    if (folded & all_in or empty & all_in or 1 in folded|all_in|empty
            or any(type(i) is not int or not 1<=i<=9 for i in folded|all_in)
            or len(set(range(1,10)) - folded - empty) < 2):
        return None
    return folded, all_in, empty


def _wagers220(obs, folded, accepted):
    total, collected, amounts = chips(obs)
    return total, collected, tuple(accepted[i-1] if i in folded else v
                                    for i,v in enumerate(amounts,1))


def isolated_error(samples):
    if len(samples) != 3:
        return False
    (i, a, left), (j, b, bad), (k, c, right) = samples
    if (j != i+1 or k != j+1 or len({a.frame_id,b.frame_id,c.frame_id}) != 3
            or not a.capture_ns < b.capture_ns < c.capture_ns
            or max(b.capture_ns-a.capture_ns,c.capture_ns-b.capture_ns) >= 2_000_000_000
            or left.status != "ok" or right.status != "ok" or bad.status != "amount_unconfirmed"
            or not left.hand_id or not left.dealer or not left.hero_cards or not left.seats
            or not left.contributions or len(left.contributions) != 9 or len(left.seats)!=9
            or not _valid_row(a,left) or not _valid_row(c,right)):
        return False
    groups = _inactive220(samples,left)
    if groups is None:
        return False
    folded,all_in,empty = groups
    pot = _wagers220(a,folded,left.contributions)
    stacks = balances(a)
    if (not confirmed(pot) or _wagers220(c,folded,left.contributions) != pot
            or left.contributions != pot[2] or right.contributions != pot[2]
            or left.pot != pot[0] or right.pot != pot[0]):
        return False
    raw = _wagers220(b,folded,left.contributions)
    if (confirmed(raw) or any(type(x) is not int or x < 0 for x in (*raw[:2],*raw[2]))
            or sum(u != v for u,v in zip((*raw[:2],*raw[2]),(*pot[:2],*pot[2]))) != 1):
        return False
    labels = read(a,"hand.action_labels")
    if (not isinstance(labels,(tuple,list)) or len(labels) != 9
            or any(value not in (None,"check","call","raise","bet","fold") for value in labels)):
        return False
    for _, o, state in samples:
        actions = read(o,"hand.action_labels")
        if (o.source_id != a.source_id or o.calibration_id != a.calibration_id or o.status != "ok"
                or state.evidence != o.frame_id or state.hand_id != left.hand_id
                or state.street != left.street or not state.seats or len(state.seats)!=9
                or not state.stacks or len(state.stacks)!=9
                or not isinstance(actions,(tuple,list)) or len(actions)!=9
                or state.hero_cards != left.hero_cards or state.visible_cards != left.visible_cards
                or state.dealer != left.dealer or read(o,"dealer") != left.dealer
                or read(o,"table_id") != read(a,"table_id") or read(o,"surface") != "table"
                or tuple(read(o,f"hero.{n}") for n in (1,2)) != left.hero_cards
                or any(read(o,f"board.{n}") != read(a,f"board.{n}") for n in range(1,6))
                or read(o,"hero.to_act") != read(a,"hero.to_act")
                or any(read(o,key) for key in ("hand.side_pot","hand.all_in","hand.settlement_banner",
                                                "identity.room_change","hand.squid_settlement_animation",
                                                "hand.external_transfers"))):
            return False
        for seat,(visible,stack,label) in enumerate(zip(balances(o),state.stacks,actions),1):
            idx = seat-1
            if seat in folded:
                if label not in (None,"fold"):
                    return False
                continue
            if state.seats[idx] != left.seats[idx] or label != labels[idx]:
                return False
            if seat in empty:
                if label is not None:
                    return False
                continue
            if (read(o,f"seat.{seat}.occupied") is False or state.seats[idx] is not True
                    or read(o,f"seat.{seat}.not_dealt") is True):
                return False
            if seat in all_in:
                if (visible not in (0,None) or stack not in (0,None)
                        or read(o,f"seat.{seat}.bet") != pot[2][idx]):
                    return False
            elif type(visible) is not int or visible<=0 or stack!=visible or visible!=stacks[idx]:
                return False
    return True


def direct_stacks(observation, state):
    """Disallow inherited or contradicted chips as an independent stack read."""
    if not state.stacks:
        return None
    return tuple(value if type(value) is int and value > 0 and value == observed else None
                 for value,observed in zip(state.stacks, balances(observation)))


def consistent(row, seat, amount):
    if type(amount) is not int or amount <= 0:
        return False
    stack = (row.get("stack_candidates") or (None,)*9)[seat-1]
    extra = (row.get("stack_supplement") or (None,)*9)[seat-1]
    direct = (row.get("direct209",row.get("stack_candidates")) or (None,)*9)[seat-1]
    return stack in (None,amount) and extra in (None,amount) and (direct == amount or extra == amount)
