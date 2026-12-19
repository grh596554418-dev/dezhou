"""Recover a paid stack strictly between a settlement and a fresh forced-bet cycle."""
from ..h5_stacks import stack_boxes, plate_value
from ..vision import normalized
from . import handlinks261, route262


def windows(groups, pending):
    wanted={g["number"] for g in pending}
    for left,right in zip(groups,groups[1:]):
        end,start=left["end"],right["start"]
        if (not wanted.isdisjoint((left["number"],right["number"]))
                and left["parts"][-1]["terminal"] and 0<start-end<=120):
            yield range(max(end,start-12),min(right["end"],start+1)+1)


def probe(row,image,canvas):
    """Independent plate crops. Preserve all original (including conflicting) reads."""
    if row["status"]!="ok" or row.get("layout")!="compact":
        return
    frame=canvas if canvas is not None else normalized(image)
    found={}
    for seat,(x,y,r,b) in enumerate(stack_boxes("compact"),1):
        for offset in (0,-4):
            left=plate_value(frame[y+offset:b+offset,x-2:r-2])
            if not left or left<1000:
                continue
            right=plate_value(frame[y+offset:b+offset,x+2:r+2])
            if left==right:
                found[str(seat)]=[left,offset]
                break
    row["plates264"]=found


def _matches(row,seat,expected):
    value=row["stack_candidates"][seat-1]
    alt=row.get("plates264",{}).get(str(seat),[None])[0]
    if value==expected:
        return True
    if expected!=alt:
        return False
    if value is None:
        return True
    # Only a single misclassified glyph is eligible for secondary review.
    a,b=str(value),str(alt)
    return len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==1


def _anchor(paid,ante,posted,opening):
    """Read the credit first. Require two distinct debit frames and independent blinds."""
    unit=opening["unit"]
    values=[]
    repaired=[]
    for s,v in enumerate(paid["stack_candidates"],1):
        if v is None:
            v=paid.get("plates264",{}).get(str(s),[None])[0]
        if not route262.amount(v) or v<unit:
            return
        values.append(v)
        blind=unit if s==opening["sb"] else 2*unit if s==opening["bb"] else 0
        pre=v-unit
        post=pre-blind
        previous=opening["stacks"][s-1]
        debited=all(_matches(row,s,pre) for row in ante)
        if not debited:
            # The moved dealer button can mask that seat's digits during the animation.
            if (s!=posted[0]["dealer"] or previous!=v or
                    not any(row["stack_candidates"][s-1] is None for row in ante)):
                return
        if previous!=v:
            # A missing stack (or one decoded with different glyphs) may only
            # be filled by actual readings on both sides of the blind posting.
            if not debited or not all(_matches(row,s,post) for row in posted):
                return
            if previous is not None and (
                    not all(row.get("plates264",{}).get(str(s),[None])[0]==pre for row in ante)
                    or not all(row.get("plates264",{}).get(str(s),[None])[0]==post for row in posted)
                    or paid.get("plates264",{}).get(str(s),[None])[0]!=v):
                return
            repaired.append(s)
    return values,repaired


def reset(left,parts,right,items,opening,times,landmarks):
    """No action crosses hands. Restrict this proof to nine active seats without transfers."""
    old,new=left["parts"][-1]["dealer"],right["parts"][0]["dealer"]
    start=right["start"]
    terminal=left["parts"][-1]["terminal"]
    last,first=parts[-1]["raw"],items[0]["raw"]
    if (not old or not new or not terminal or opening["dealt"]!=list(range(1,10)) or
            route262.after(old,opening["dealt"])[0]!=new or
            first["capture93"]["reason"] in handlinks261.HARD_CUTS or
            first["capture93"].get("room")!=last["capture93"].get("room") or
            handlinks261.HARD_STOPS.intersection(last["pending_reasons"]) or
            opening["opening"]!=start or right["end"]<=start or
            not 0<start-left["end"]<=120 or times[start]-times[left["end"]]>10_000_000_000):
        return
    posted=[landmarks.get(f) for f in (start,start+1)]
    bets=[0]*9
    unit=opening["unit"]
    bets[opening["sb"]-1]=unit
    bets[opening["bb"]-1]=2*unit
    if any(not r or r["dealer"]!=new or r["status"]!="ok" or r.get("banner")
           or r.get("pot")!=12*unit or list(r.get("contributions") or [])!=bets
           or any(r.get("action_labels") or []) or any(r.get("board") or []) for r in posted):
        return
    rooms={first["capture93"].get("room")}-{None}
    moved=False
    begin=max(max(terminal),start-12)
    if any(not 0<b-a<2_000_000_000 for a,b in zip(times[left["end"]:begin],times[left["end"]+1:begin+1])):
        return
    for i in range(begin,start+2):
        row=landmarks.get(i)
        if (not row or row["capture_ns"]!=times[i] or row.get("frame")!=i or
                (i>begin and not 0<times[i]-times[i-1]<2_000_000_000) or
                row.get("status") not in ("ok","table_layout_unconfirmed") or
                row.get("layout") not in (None,"compact") or
                row.get("transfers") or row.get("squid_animation") or row.get("room_change")
                or row["dealer"] not in (None,old,new) or (moved and row["dealer"]==old)):
            return
        moved |= row["dealer"]==new
        if row.get("room"):
            rooms.add(row["room"])
    if len(rooms)>1:
        return
    proofs=[]
    for i in range(begin,start-2):
        paid=landmarks[i]
        ante=[landmarks[i+1],landmarks[i+2]]
        if (paid["dealer"]!=old or any(r["banner"] is not True for r in (paid,*ante))
                or any(r["status"]!="ok"
                or r.get("layout")!="compact" or any(r.get("board") or [])
                or len(r.get("stack_candidates") or ())!=9 for r in (paid,*ante,*posted))):
            continue
        result=_anchor(paid,ante,posted,opening)
        if result:
            values,repaired=result
            proofs.append(dict(frames=[i,i+1,i+2,start,start+1],balances=values,
                               repaired=repaired,unit=unit,posts=bets))
    if len(proofs)==1:
        return proofs[0]
