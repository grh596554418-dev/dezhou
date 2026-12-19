"""UI position fallback. Keep it separate from the shared action tracker."""
from ..seat_rules import CLOCKWISE_SEATS


def display_positions(original, positions, tracker):
    item = original["table"]["dealer"]
    seat = item.get("value")
    source, table, hand, street = original["boundary"]
    if (type(seat) is not int or seat not in CLOCKWISE_SEATS or item.get("status") != "known"
            or item.get("source","frame") != "frame" or item.get("held")
            or item.get("evidence",original["frame"]) != original["frame"]):
        return positions if hand else {}
    occupied = original.get("occupied")
    if occupied and occupied[seat-1] is False:
        return {}
    if not hand:
        return {seat:"BTN"}
    if positions.get(seat) == "BTN":
        return positions
    if tracker.hand == (source,table,hand) and tracker.positions.get(seat) == "BTN":
        return dict(tracker.positions)
    return {seat:"BTN"}

