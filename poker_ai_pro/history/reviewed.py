"""Validate the action order and chip ledger of reviewed 2/4 and 3/6 replay hands."""

import re
from ..seat_rules import after, blind_seats, raise_increment
from ..poker_math.ledger import drop_refund


PLAYER_SEATS = set(range(1, 10))
STREETS = ("preflop", "flop", "turn", "river")
KINDS = dict(b="blind", f="fold", c="call", r="raise", x="check", t="bet")


def verified_actions(hand):
    board = tuple(hand["board"])
    cards = board+tuple(card for holding in hand.get("cards", {}).values() for card in holding)
    if (len(board) not in (0, 3, 4, 5) or len(set(cards)) != len(cards)
            or any(not re.fullmatch("[2-9TJQKA][cdhs]", card) for card in cards)
            or len(hand["streets"]) != max(1, len(board)-1)):
        raise ValueError("Inconsistent visible cards or street count.")

    dealt = PLAYER_SEATS-set(hand.get("undealt", ()))
    active = dealt.copy()
    sb, bb = blind_seats(hand["button"], dealt)
    small, big = hand.get("blinds", (3, 6))
    if (small, big) not in ((2, 4), (3, 6)):
        raise ValueError("Unsupported blind structure.")
    ante = hand.get("ante", small)
    if type(ante) is not int or ante < 0:
        raise ValueError("Missing or invalid per-player ante.")
    invested = dict.fromkeys(active, ante)
    actions = []
    refunds = []
    for street, line in zip(STREETS, hand["streets"]):
        amounts = dict.fromkeys(PLAYER_SEATS, 0)
        increment = big
        pending = [seat for seat in after(bb if street == "preflop" else hand["button"]) if seat in active]
        for token in line.split():
            parsed = re.fullmatch(r"([1-9])([bfcrxt])(\d*)", token)
            if not parsed:
                raise ValueError(f"Invalid action {token}.")
            seat_string, code, value = parsed.groups()
            seat, kind, amount = int(seat_string), KINDS[code], int(value or 0)
            if (kind in ("check","fold") and value) or (kind not in ("check","fold") and not amount):
                raise ValueError(f"Unexpected amount at {token}.")
            high = max(amounts.values())
            if kind == "blind":
                expected = [(sb, small), (bb, big)]
                if len(actions) >= 2 or street != "preflop" or (seat, amount) != expected[len(actions)]:
                    raise ValueError("Unexpected blind.")
            else:
                if len(actions)<2 or not pending or seat != pending.pop(0) or len(active) < 2:
                    raise ValueError(f"Out-of-order action {street} {token}.")
            delta = amount-amounts[seat] if kind == "raise" else amount
            if (kind == "raise" and (not high or amount <= high) or kind == "bet" and high != 0
                    or kind == "call" and amounts[seat]+delta != high
                    or kind == "check" and amounts[seat] != high):
                raise ValueError(f"Amounts do not agree at {street} {token}.")
            if kind == "fold":
                active.remove(seat)
            if kind in ("bet", "raise"):
                # This compact transcript has no stack evidence to certify a short all-in.
                # Leave it for the full stack-aware ledger instead of approving it here.
                increment = raise_increment(high,amount,increment,None)
                pending = [candidate for candidate in after(seat) if candidate in active and candidate != seat]
            amounts[seat] += delta
            invested[seat] += delta
            number = len(actions)+1
            inferred = street == "preflop" and (number in hand.get("inferred_preflop_actions", ())
                                                 or number >= hand.get("inferred_preflop_from", 1000))
            actions.append(dict(player=seat, street=street, kind=kind, raw_amount=amount, amount=delta,
                                semantics="raise_to" if kind == "raise" else "incremental",
                                provenance="inferred" if inferred else "imported", token=token))
        if len(active) > 1 and (pending or len({amounts[seat] for seat in active}) != 1):
            raise ValueError(f"Street does not close: {street}.")
        winner, refund = drop_refund(amounts,active)
        if refund:
            refunds.append((winner, refund))
    payouts = hand.get("payouts")
    if payouts is not None:
        from ..poker_math.cards import showdown_ranks

        amounts = {int(seat): amount for seat, amount in payouts.items()}
        holes = {int(seat): tuple(cards) for seat, cards in hand.get("cards", {}).items()}
        if len(amounts) < 2 or len(board) != 5 or not hand.get("showdown") or set(holes) != active:
            raise ValueError("Split settlement requires all live showdown cards.")
        ranks = showdown_ranks(board, holes)
        winners = {seat for seat, rank in ranks.items() if rank == max(ranks.values())}
        refund = sum(value for _, value in refunds)
        if (winners != amounts.keys() or any(type(value) is not int or value <= 0 for value in amounts.values())
                or max(amounts.values())-min(amounts.values()) > 1
                or refund != hand["refund"] or sum(invested.values())-refund != hand["pot"]
                or hand["pot"]-sum(amounts.values()) not in range(3*big+1)
                or any(payout+sum(value for receiver, value in refunds if receiver == seat)-invested[seat]
                       != hand["nets"].get(str(seat)) for seat, payout in amounts.items())):
            raise ValueError("Split settlement does not reconcile.")
        return actions, refunds
    winner = hand["winner"]
    if winner not in active or (len(active) > 1) != hand.get("showdown", False):
        raise ValueError("Final action does not agree with winner/showdown.")
    refund = sum(value for _, value in refunds)
    if (refund != hand["refund"] or sum(invested.values())-refund != hand["pot"]
            or hand["payout"]+sum(value for seat, value in refunds if seat == winner)-invested[winner] != hand["net"]
            or hand["pot"]-hand["payout"] not in range(3*big+1)):
        raise ValueError("Net settlement does not reconcile.")
    return actions, refunds
