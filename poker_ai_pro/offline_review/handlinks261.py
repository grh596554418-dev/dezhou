"""Read-only cut evidence. A link requests joint review, never an action or import."""
from bisect import bisect_left, bisect_right
import json
from typing import NamedTuple

HARD_CUTS = {"room_changed", "room_glyphs_changed", "layout_changed",
             "left_table", "reoccupied_seat", "lineup_changed"}
HARD_STOPS = {"capture93_"+name for name in HARD_CUTS}


class Edge(NamedTuple):
    first: dict
    last: dict
    room: object
    cut: bool


def edge(raw):
    observations = raw.get("observations") or ()
    cut = any(reason in {"capture93_surface_unconfirmed", "capture93_capture_gap",
                         "capture93_receipt_obscured"} for reason in raw.get("pending_reasons", ()))
    return Edge(observations[0] if observations else {}, observations[-1] if observations else {},
                (raw.get("capture93") or {}).get("room"), cut)


def round_cues(path, count):
    """Optional sparse live hand numbers. Never carry a serial across a missing prefix."""
    frames, rows = [], []
    try:
        with path.open(encoding="utf-8-sig") as source:
            for line in source:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("schema") != 157:
                    return None
                at, serial = row.get("frame"), row.get("serial")
                if (type(at) is not int or not 0 <= at < count or frames and at <= frames[-1]
                        or type(serial) is not int or serial < 0):
                    return None
                frames.append(at)
                rows.append((at, serial, bool(row.get("switched") or row.get("changed"))))
    except (OSError, ValueError):
        return None
    return frames, rows


def _amount(x):
    return type(x) is int and x >= 0


def _vector(row, key):
    values = row.get(key)
    return (isinstance(values, (list, tuple)) and len(values)==9
            and all(_amount(n) for n in values))


def _funds(left, right):
    """False for contradictions, None for incomplete observations, True for conservation."""
    a, b = left.get("pot"), right.get("pot")
    if not (_amount(a) and _amount(b)):
        return None
    if b < a or not a:
        return False
    old, new = left.get("board"), right.get("board")
    if not all(isinstance(x, (list, tuple)) and len(x) in (0, 3, 4, 5) for x in (old,new)):
        return None
    if new[:len(old)] != old:
        return False
    if not all(_vector(r, "contributions") for r in (left, right)):
        return None
    x, y = left["contributions"], right["contributions"]
    if sum(x) > a or sum(y) > b:
        return False
    # In one street no investment can disappear. At a street change only
    # the previous amounts enter the collected pot; new wagers cost chips.
    if old == new:
        required = [q-p for p,q in zip(x,y)]
        if min(required) < 0 or sum(required) != b-a:
            return False
    else:
        required = y
        if sum(y) > b-a:
            return False
    if not all(_vector(r,"stack_candidates") for r in (left,right)):
        return None
    spent = [p-q for p,q in zip(left["stack_candidates"],right["stack_candidates"])]
    if sum(spent)!=b-a or any(p<q for p,q in zip(spent,required)):
        return False
    return True


def compare(group, part, gap, edges, cues):
    """False vetoes all links, None leaves only the original narrow visual checks."""
    prev = group["parts"][-1]
    a, b = prev["end"], part["start"]
    if any(p.ns >= q.ns for p,q in zip(gap,gap[1:])):
        return False
    for key in ("pot","collected"):
        values = [getattr(f,key) for f in gap if _amount(getattr(f,key))]
        if any(q < p for p,q in zip(values,values[1:])):
            return False
    board = (part.get("board") or "").split(",")
    exposed = bool(prev.get("board"))
    for f in gap:
        if any(v and (i >= len(board) or board[i]!=v) for i,v in enumerate(f.board)):
            return False
        if exposed and len(f.board)>=3 and all(x is False for x in f.board[:3]):
            return False
        exposed |= len(f.board)>=3 and all(f.board[:3])
    serials = set()
    if cues:
        indexes, rows = cues
        for n, serial, changed in rows[bisect_left(indexes,group["start"]):bisect_right(indexes,part["end"])]:
            if a<=n<=b and changed:
                return False
            if serial:
                serials.add(serial)
        if len(serials)>1:
            return False
    if not edges:
        return None
    l, r = edges[prev["id"]], edges[part["id"]]
    if l.room and r.room and l.room!=r.room:
        return False
    if l.last.get("frame")!=a or r.first.get("frame")!=b:
        return None
    conservation = _funds(l.last,r.first)
    if conservation is not True:
        return conservation
    if not l.cut or part["boundary"] not in ("capture_gap","surface_unconfirmed","receipt_obscured"):
        return None
    if any(q.ns-p.ns >= 2_000_000_000 for p,q in zip(gap,gap[1:])):
        return None
    if l.last.get("board"):
        return "stacks_and_board"
    if serials:
        return "stacks_and_live_serial"
    if set(gap[0].folded).intersection(gap[-1].folded):
        return "stacks_and_fold"
    return None
