"""Veto observable table-rule mismatches. Never switch configured stakes."""
from .seat_rules import blind_seats
from .squid86 import BADGES,COUNTERS,SEATS


def inspect(observation,unit,game,prior=None):
    def read(key):
        f = observation.fields.get(key)
        if f and .78<=f.confidence<=1:
            return f.value

    button = read("dealer")
    wagers = [read(f"seat.{s}.bet") for s in SEATS]
    occupied = [read(f"seat.{s}.occupied") for s in SEATS]
    active = [s for s in SEATS if occupied[s-1] is True and read(f"seat.{s}.not_dealt") is not True]
    total,collected = read("pot.total"),read("pot.collected")
    observed = None
    if (type(button) is int and button in active and len(active)>=2 and
            all(type(x) is bool for x in occupied) and
            all(read(f"board.{i}") is False for i in range(1,6)) and
            all(type(x) is int and x>=0 for x in (total,collected,*wagers)) and
            sum(wagers)+collected==total and sum(x>0 for x in wagers)==2):
        sb,bb = blind_seats(button,active)
        small = wagers[sb-1]
        if small in (2,3) and wagers[bb-1]==2*small and collected==small*len(active):
            observed = small
    counter = read("squid.remaining")
    badge = [read(f"squid.seat.{s}") for s in SEATS]
    classic = (type(counter) is int and 1<=counter<=8 and
               observation.fields["squid.remaining"].reason in COUNTERS and
               all(x in ("present","absent") and observation.fields[f"squid.seat.{s}"].reason in BADGES[x]
                   for s,x in enumerate(badge,1)) and badge.count("present")+counter==8)
    conflicts = set((prior or {}).get("conflicts",()))
    if observed is not None and unit in (2,3):
        if observed!=unit:
            conflicts.add("stakes")
        else:
            conflicts.discard("stakes")
    if classic and game=="standard":
        conflicts.add("game")
    matched = observed is not None and observed==unit
    return dict(status="conflict" if conflicts else "matched" if matched else "unknown",
                configured_ante=unit,observed_ante=observed,classic_signal=classic,
                conflicts=sorted(conflicts))
