"""Recheck malformed intermediate totals only after a balanced anchor arrives."""
from .continuity207 import RECOGNITION
from .reveal208 import read, balances, _valid_row, unchanged_reveal


def restore(history, rows, gap):
    end, current, right = history[-1]
    start = next((i for i in range(len(history)-3,-1,-1) if history[i][2].status=="ok"),None)
    if start is None:
        return False
    samples = list(history)[start:]
    first, origin, left = samples[0]
    base = read(origin,"pot.collected")
    if (not left.contributions or not left.stacks or not right.contributions
            or type(base) is not int or left.pot != base+sum(left.contributions)
            or not left.hero_cards or not left.dealer or not _valid_row(origin,left)
            or not _valid_row(current,right) or len(rows)<len(samples)-1):
        return False
    paid, stacks = left.contributions, left.stacks
    folded = set(left.folded217)
    recovered = []
    stamp = origin.capture_ns
    for j,(frame,o,s) in enumerate(samples[1:],1):
        if (s.hand_id!=left.hand_id or s.evidence!=o.frame_id or s.dealer!=left.dealer
                or s.hero_cards!=left.hero_cards or not s.stacks or not s.seats
                or origin.source_id!=o.source_id or origin.calibration_id!=o.calibration_id
                or read(origin,"table_id")!=read(o,"table_id") or not _valid_row(o,s)):
            return False
        if frame==end and gap:
            event, sequence = gap
            if (event["kind"]!=RECOGNITION or sequence[0][0]!=frame-1-len(sequence[1:-1])
                    or sequence[0][0]!=samples[-2][0] or paid!=left.contributions
                    or left.pot!=right.pot or not unchanged_reveal((samples[0],*sequence[1:]))):
                return False
            break
        if (frame!=first+j or not 0<o.capture_ns-stamp<2_000_000_000 or s.street!=left.street
                or s.visible_cards!=left.visible_cards or read(o,"pot.collected")!=base):
            return False
        stamp = o.capture_ns
        raw = read(o,"pot.total")
        item = o.fields.get("pot.total")
        missing = raw is None and (item is None or (
            item.value is None and "conflict" not in (item.reason or "")))
        if frame!=end and (s.status!="amount_unconfirmed" or s.hero_to_act
                           or not (missing or type(raw) is int and 0<=raw<base)):
            return False
        direct = balances(o)
        trial = list(paid)
        changes = 0
        for seat,(prev,now) in enumerate(zip(stacks,s.stacks),1):
            if seat in folded:
                continue
            if (type(prev) is not int or type(now) is not int or not 0<now<=prev
                    or now!=direct[seat-1] or s.seats[seat-1] is not True):
                return False
            changes += now!=prev
            trial[seat-1]+=prev-now
            if read(o,f"seat.{seat}.bet") not in (None,trial[seat-1]):
                return False
        if changes>1:
            return False
        paid,stacks=tuple(trial),s.stacks
        if frame==end:
            if right.contributions!=paid or right.pot!=raw or raw!=base+sum(paid):
                return False
        else:
            recovered.append((frame,paid,base+sum(paid)))
    target = rows[-len(recovered):]
    if [r["frame"] for r in target]!=[v[0] for v in recovered]:
        return False
    for row,(_,amounts,total) in zip(target,recovered):
        row.update(pot=total,contributions=amounts,restored229=(first,end))
    return True
