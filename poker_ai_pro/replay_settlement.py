"""Derive single-winner settlements from a complete replay ledger and visible receipts."""

from .closing93 import checked_boundaries
from .history.reviewed import KINDS, PLAYER_SEATS, STREETS, verified_actions
from .poker_math.settlement import capped_fee


def settlement_candidates(window, route):
    actions = route["actions"]
    if route["unordered_frames"] or len(actions) < 3 or any(e["amount"] is None for e in actions):
        return []
    if [e["kind"] for e in actions[:2]] != ["blind", "blind"]:
        return []
    sb, bb = (e["amount"] for e in actions[:2])
    dealt = {e["seat"] for e in actions}
    if (sb, bb) not in ((2, 4), (3, 6)):
        return []
    rows = window["observations"]
    opening = next((r for r in rows if r["frame"] == actions[0]["frame"]), None)
    if not opening or opening["pot"] is None:
        return []
    ante, residual = divmod(opening["pot"]-sb-bb, len(dealt))
    # At a sparsely observed 2/4 table, twice as many half-antes could
    # explain the same opening. Do not infer an exceptional ante in that case.
    full_ante = bb == 4 and ante == bb and 2*len(dealt) > len(PLAYER_SEATS)
    if residual or not (ante == sb or full_ante):
        return []
    boundaries = checked_boundaries(rows, route, dealt, window["table"][1], sb)
    if boundaries is None:
        return []
    invested = dict.fromkeys(dealt, ante)
    remaining = dealt.copy()
    codes = {kind: code for code, kind in KINDS.items()}
    streets = []
    refund = 0
    final_total = None
    board = rows[-1]["board"]
    if board is None or window["street_order"] != list(STREETS[:max(1, len(board)-1)]):
        return []
    for street in window["street_order"]:
        wagers = dict.fromkeys(dealt, 0)
        tokens = []
        for event in (e for e in actions if e["street"] == street):
            seat, kind, amount = event["seat"], event["kind"], event["amount"]
            if seat not in remaining or kind not in codes:
                return []
            if kind == "fold":
                remaining.remove(seat)
            delta = amount-wagers[seat] if kind == "raise" else amount
            if delta < 0:
                return []
            wagers[seat] += delta
            invested[seat] += delta
            tokens.append(f"{seat}{codes[kind]}{amount or ''}")
        if not tokens:
            return []
        streets.append(" ".join(tokens))
        final_total = sum(invested.values())
        if street in boundaries:
            if boundaries[street]["collected_after"] != final_total:
                return []
        elif not any(r["street"] == street and r["pot"] == final_total for r in rows):
            return []
        high, second = sorted(wagers.values(), reverse=True)[:2]
        if high > second:
            if street != window["street_order"][-1] or len(remaining) != 1:
                return []
            refund = high-second
    pot = final_total-refund
    # Distinct rounding hypotheses can predict the same receipt. Count the amount once.
    roundings = ("floor", "nearest") if bb == 4 else ("floor",)
    payouts = {pot-capped_fee(pot,bb,rule) for rule in roundings}
    if len(remaining) > 1 and len(board) != 5:
        return []
    candidates = []
    for seat in sorted(remaining):
        hand = dict(button=window["table"][1], blinds=[sb, bb], undealt=sorted(PLAYER_SEATS-dealt),
                    board=list(board), streets=streets, winner=seat, showdown=len(remaining)>1,
                    pot=pot, refund=refund, ante=ante)
        inferred = [i for i, event in enumerate(actions, 1) if event["street"] == "preflop"
                    and event["basis"] not in ("button_and_posted_blinds", "action_text")]
        if boundaries:
            hand["collection_evidence93"] = list(boundaries.values())
        if inferred:
            hand["inferred_preflop_actions"] = inferred
        for payout in sorted(payouts):
            candidate = dict(hand, payout=payout, net=payout+refund-invested[seat])
            try:
                verified_actions(candidate)
            except ValueError:
                continue
            candidates.append(candidate)
    return candidates


def visible_receipt(window, candidates, index, nets, stacks):
    """Require a unique seat and agreement with either its stack credit or its signed net."""
    matches = []
    rows = window["observations"]
    for hand in candidates:
        seat = hand["winner"]
        if nets and any(v is not None and (s != seat or v != hand["net"])
                        for s, v in enumerate(nets, 1)):
            continue
        gross = hand["payout"]+hand["refund"]
        last = next((r for r in reversed(rows) if r["street"] == window["street_order"][-1]
                     and r["pot_display_candidate"] == hand["pot"]+hand["refund"]
                     and r["stack_candidates"][seat-1] is not None), None)
        closing = stacks[seat-1]
        receipt = None
        if last and closing is not None:
            before = last["stack_candidates"][seat-1]
            if closing-before == gross:
                receipt = dict(seat=seat, before_frame=last["frame"], before=before,
                               after_frame=index, after=closing, credit=gross)
            elif closing != before:
                continue
        if receipt or nets and nets[seat-1] == hand["net"]:
            matches.append((hand, receipt))
    return matches[0] if len(matches) == 1 else (None, None)
