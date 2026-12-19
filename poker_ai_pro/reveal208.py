"""Allow only observed, unchanged chips through a contiguous board reveal."""
from .live_equity import STREETS


def read(observation, name):
    field = observation.fields.get(name)
    return (field.value if field and .78 <= field.confidence <= 1
            and "conflict" not in (field.reason or "") else None)


def _valid_row(o, s, *, known_all_in=False):
    return (o.status == "ok" and read(o,"surface") == "table"
            and not getattr(s,"money_conflict",None)
            and (known_all_in or not read(o,"hand.all_in"))
            and not any(read(o,k) for k in ("hand.settlement_banner","hand.squid_settlement_animation",
                                             "identity.room_change","hand.external_transfers","hand.side_pot")))


def chips(o):
    return (read(o,"pot.total"), read(o,"pot.collected"),
            tuple(read(o,f"seat.{i}.bet") for i in range(1,10)))


def balances(o):
    return tuple(read(o,f"seat.{i}.stack") for i in range(1,10))


def confirmed(amounts):
    total, collected, bets = amounts
    return (all(type(x) is int and x >= 0 for x in (total,collected,*bets))
            and total == collected+sum(bets))


def _reveal_money(observation, expected, folded, empty, all_in):
    total, collected, raw = chips(observation)
    # Folded dead money comes from the earlier accepted hand ledger. A
    # merely missing bet at a seat that can act must never be filled here.
    return total, collected, tuple(
        expected[s-1] if s in folded or (s in empty | all_in and n is None) else n
        for s,n in enumerate(raw,1))


def unchanged_reveal(samples):
    """The only movement allowed is collection of the prior street in full.

    The original action parser and ledger still check ordering, street closure,
    individual contributions, stacks and legality. Never synthesize an action.
    """
    if not 3 <= len(samples) <= 10:
        return False
    _, first, left = samples[0]
    _, last, right = samples[-1]
    if (left.status != "ok" or right.status != "ok" or not left.hand_id
            or left.hand_id != right.hand_id or left.street not in STREETS
            or right.street not in STREETS or STREETS.index(right.street) != STREETS.index(left.street)+1
            or left.evidence != first.frame_id or right.evidence != last.frame_id
            or not left.dealer or left.dealer != right.dealer
            or not left.stacks or not right.stacks
            or not left.seats or not right.seats
            or not left.hero_cards or left.hero_cards != right.hero_cards
            or left.contributions is None or right.contributions != (0,)*9):
        return False
    seats = set(range(1,10))
    folded = set(getattr(left,"folded217",()))
    proof = getattr(right,"prior_folds220",())
    if proof and proof[0] == left.evidence:
        folded.update(proof[1])
    all_in = set(getattr(left,"all_in220",()))
    empty = {i for i in seats if i not in folded and left.seats[i-1] is False
             and left.contributions[i-1]==0 and right.seats[i-1] is False
             and all(read(o,f"seat.{i}.occupied") is False for _,o,_ in samples)}
    actors = seats - folded - empty - all_in
    if (any(type(n) is not int or n not in seats for n in folded|all_in)
            or 1 not in actors or len(actors | all_in)<2 or all_in & (folded | empty)
            or not actors or any(left.seats[s-1] is not True or right.seats[s-1] is not True
                                 for s in actors | all_in)
            or any(left.stacks[s-1] not in (None,0) or right.stacks[s-1] not in (None,0)
                   for s in all_in)):
        return False
    before = _reveal_money(first,left.contributions,folded,empty,all_in)
    if (getattr(left,"fold_source224",None) and folded) or getattr(left,"closing_source228",None):
        before = (*before[:2],tuple(v if v is not None else old
                                   for v,old in zip(before[2],left.contributions)))
    after = _reveal_money(last,right.contributions,folded,empty,all_in)
    if (not confirmed(before) or not confirmed(after) or before[0] != left.pot
            or before[2] != left.contributions or after != (right.pot,right.pot,(0,)*9)):
        return False
    stacks = balances(first)
    collected_stacks = list(stacks)
    if left.pot != right.pot:
        # One already labelled call can settle at the start of collection.
        # The route layer still requires exactly one pending caller.
        candidates = [i-1 for i in actors if left.stacks[i-1]!=right.stacks[i-1]]
        direct = read(first,"hand.action_labels")
        if (len(candidates)!=1 or not isinstance(direct,(list,tuple)) or len(direct)!=9
                or all_in or right.pot <= left.pot):
            return False
        j = candidates[0]
        due = max(left.contributions)-left.contributions[j]
        if (direct[j]!="call" or due!=right.pot-left.pot or type(stacks[j]) is not int
                or stacks[j]<=due):
            return False
        collected_stacks[j] -= due
    if any(type(stacks[s-1]) is not int or stacks[s-1]<=0
           or left.stacks[s-1]!=stacks[s-1] or right.stacks[s-1]!=collected_stacks[s-1] for s in actors):
        return False
    old_board = tuple(left.visible_cards or ())
    board = tuple(right.visible_cards or ())
    if (len(board) != {"flop":3,"turn":4,"river":5}[right.street]
            or board[:len(old_board)] != old_board or len(set((*board,*left.hero_cards))) != len(board)+2):
        return False
    prior_labels = read(first,"hand.action_labels")
    if not isinstance(prior_labels,(tuple,list)) or len(prior_labels) != 9:
        return False
    seen = set()
    table = read(first,"table_id")
    for index, (_, o, s) in enumerate(samples):
        amounts = balances(o)
        if (not _valid_row(o,s,known_all_in=bool(all_in)) or o.source_id != first.source_id
                or o.calibration_id != first.calibration_id or read(o,"table_id") != table
                or read(o,"dealer") != left.dealer
                or any(amounts[n-1]!=(collected_stacks if index else stacks)[n-1] for n in actors)
                or any(amounts[n-1] not in (None,0) for n in all_in)
                or tuple(read(o,f"hero.{n}") for n in (1,2)) != left.hero_cards
                or any(read(o,f"seat.{n}.occupied") is False or read(o,f"seat.{n}.not_dealt") is True
                       for n in actors | all_in)):
            return False
        labels = read(o,"hand.action_labels")
        if (not isinstance(labels,(tuple,list)) or len(labels) != 9 or
                any(v not in (None,"fold","check","call","raise","bet") for v in labels)
                or any(labels[n-1] is not None for n in empty)
                or any(labels[n-1] not in (None,prior_labels[n-1]) for n in all_in)):
            return False
        if 0 < index < len(samples)-1:
            # Controls can appear one frame before the tracker binds the
            # complete new street. Only the identical still-open turn qualifies.
            same_turn = (index == len(samples)-2 and s.status == "awaiting_confirmation"
                         and read(last,"hero.to_act") is True and right.hero_to_act is True
                         and labels == read(last,"hand.action_labels")
                         and all(read(o,f"board.{j+1}") == card for j,card in enumerate(board)))
            if (s.status not in ("board_in_transition","key_field_unconfirmed","awaiting_confirmation")
                    or (read(o,"hero.to_act") is True and not same_turn)
                    or _reveal_money(o,right.contributions,folded,empty,all_in) != after
                    or any(labels[n-1] not in (None,prior_labels[n-1]) for n in actors)):
                return False
        for pos in range(5):
            card = read(o,f"board.{pos+1}")
            if pos < len(old_board) and card != old_board[pos]:
                return False
            if card is False or card is None:
                if pos in seen or (o is last and pos < len(board)):
                    return False
            elif pos >= len(board) or card != board[pos] or o is first and pos >= len(old_board):
                return False
            else:
                seen.add(pos)
    return True
