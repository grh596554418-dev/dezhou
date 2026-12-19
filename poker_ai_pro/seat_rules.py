"""Clockwise seat layout and cumulative NLHE full-increment rules.

Screen seat numbers descend clockwise. An explicitly supplied ring is
authoritative for replay data, which may use a different seat convention.
"""

CLOCKWISE_SEATS = (1, 9, 8, 7, 6, 5, 4, 3, 2)
PREFLOP_POSITIONS = {
    3: (), 4: ("UTG",), 5: ("UTG", "CO"), 6: ("UTG", "HJ", "CO"),
    7: ("UTG", "LJ", "HJ", "CO"),
    8: ("UTG", "UTG+1", "LJ", "HJ", "CO"),
    9: ("UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO"),
}


def rotate_after(order, seat):
    index = order.index(seat)+1
    return list(order[index:])+list(order[:index])


def after(seat, players=CLOCKWISE_SEATS):
    return [s for s in rotate_after(CLOCKWISE_SEATS, seat) if s in players]


def blind_seats(button, dealt, *, ring=CLOCKWISE_SEATS):
    seats = tuple(dealt)
    if (not 2 <= len(seats) <= 9 or button not in seats or type(button) is not int
            or len(set(seats)) != len(seats) or len(set(ring)) != len(ring)
            or any(type(s) is not int or s not in CLOCKWISE_SEATS or s not in ring for s in seats)):
        raise ValueError("Invalid dealer or dealt seats")
    following = [s for s in rotate_after(ring, button) if s in seats]
    return (button, following[0]) if len(seats)==2 else tuple(following[:2])


def positions_by_seat(button, dealt, *, heads_up_button="BTN / SB", ring=CLOCKWISE_SEATS):
    sb, bb = blind_seats(button, dealt, ring=ring)
    if len(dealt)==2:
        return {sb: heads_up_button, bb: "BB"}
    seats = [s for s in rotate_after(ring, button) if s in dealt]
    return dict(zip(seats, ("SB", "BB", *PREFLOP_POSITIONS[len(seats)], "BTN"), strict=True))


def reopened(seat, acted, high, last_full):
    """Raise rights reopen after cumulative increases since this seat last acted."""
    return seat not in acted or high-acted[seat] >= last_full


def raise_increment(high, target, last_full, ceiling):
    """Return the next minimum increment, preserving it on a short all-in."""
    if (any(type(v) is not int for v in (high,target,last_full))
            or not 0 <= high < target or last_full <= 0
            or (ceiling is not None and (type(ceiling) is not int or target>ceiling))):
        raise ValueError("Invalid raise target or stack")
    inc = target-high
    if inc < last_full and target != ceiling:
        raise ValueError("Historical short increase is not all-in")
    return max(inc,last_full)
