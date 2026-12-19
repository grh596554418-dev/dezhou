"""Complete centered pot lines and conservative occlusion checks."""
from collections import Counter
from itertools import product
import cv2
import numpy as np

from . import replay_evidence as evidence
from .h5_stacks import plate_value


def split_lower(gray, width):
    """Separate joined lower-line strokes on the compact eight-pixel grid."""
    count = round(width/8)
    if not 2 <= count <= 5:
        return None
    values = []
    for threshold in (145,150,155):
        glyphs = []
        for start in range(23-4*count,23+4*count,8):
            mask = cv2.inRange(gray[:,start:start+8],threshold,255)
            x,y,w,h = cv2.boundingRect(mask)
            if not 8<=h<=12 or w<2:
                return None
            glyphs.append(mask[y:y+h,x:x+w])
        values.append(evidence.number_from_glyphs(glyphs,"white","fullwhite"))
    return values[0] if len(set(values))==1 else None


def line(region, top, original):
    """Reject a partial run. Touching strokes can separate at a higher cutoff."""
    red = region[:, :, 2]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    compact = region.shape[0] != 21
    pitch = (8.8 if compact else 9.4) if top else 8.3
    centre = 33.5 if top else 22.8
    color = red.astype(np.int16) - region[:,:,1]
    covered = np.count_nonzero(color[:,10:35] > 42) > 24
    x,y,w,height = cv2.boundingRect(cv2.inRange(red,135,255))
    if not w:
        return original
    if not top and covered:
        return None
    if not top and compact and abs(x+w/2-centre)<=1.5 and height<=12:
        split = split_lower(gray,w)
        if split and (not original or len(str(split))>len(str(original))):
            return split
    votes = Counter()
    plate = plate_value(region)
    for channel, levels in ((gray,(146,154,162,170,178,186,190)), (red,(120,140,155,170))):
        image = cv2.cvtColor(channel, cv2.COLOR_GRAY2BGR)
        for threshold in levels:
            glyphs = evidence.white_glyphs(image, threshold)
            count = len(glyphs)
            if not 1 <= count <= 6:
                continue
            size = pitch*count
            if w > size+2 or w < size-5 or abs(x+w/2-centre)>2:
                if not plate or len(str(plate))!=count or (original and (
                        len(str(original))>count or len(str(original))==count and (top or plate==original))):
                    continue
            amount = evidence.number_from_glyphs(glyphs,"white","fullwhite")
            if amount and len(str(amount)) == count:
                votes[amount] += 1
    if len(votes)==1:
        value, support = votes.most_common(1)[0]
        if support >= 2 or plate==value:
            return value
    if top and (covered or (original and (w>pitch*len(str(original))+3
            or abs(x+w/2-centre)>3 or height>13 or y==0))):
        return None
    return original


def covered_base(region, total, rows):
    """Only one hidden final digit, with a visible prefix and unique balance."""
    if not total or len(rows)!=9 or any(not row or len(row)>3 for row in rows):
        return None
    red = region[:,:,2].astype(np.int16)-region[:,:,1]
    if np.count_nonzero(red[:,25:36]>42)<50:
        return None
    prefix = plate_value(region)
    if type(prefix) is not int or prefix<10:
        return None
    matches = []
    for bets in product(*rows):
        base = total-sum(bets)
        if base//10 == prefix:
            matches.append((base,bets))
            if len(matches)>1:
                return None
    return matches[0] if matches else None


def complete_line240(region, top, value):
    """Verify the actual run, excluding moving chip highlights from its width."""
    from .h5_831 import column_glyphs
    pitch = (9.4 if region.shape[0]==21 else 8.8) if top else 8.3
    centre = 33.5 if top else 22.8
    gray = cv2.cvtColor(region,cv2.COLOR_BGR2GRAY)
    length = len(str(value))
    masks = set()
    for threshold in (146,154,162,170,178,186,190):
        mask = cv2.inRange(gray,threshold,255)
        parts = column_glyphs(mask,height_range=(8,15),width_range=(2,10),area_range=(10,90))
        if len(parts)!=length:
            continue
        left = parts[0][0]
        right = parts[-1][0]+parts[-1][2].shape[1]
        if (abs((left+right)/2-centre)>1.75
                or not pitch*length-5 <= right-left <= pitch*length+2
                or any(abs(x+g.shape[1]/2-(centre+pitch*(i-(length-1)/2)))>2
                       for i,(x,y,g) in enumerate(parts))):
            continue
        if evidence.number_from_glyphs([g for x,y,g in parts],"white","fullwhite")==value:
            masks.add(mask[:,left:right].tobytes())
    return len(masks)>=2


def calibrate(frame, geometry, fields):
    from . import h5_831 as h
    from .observation import Field
    if geometry not in ("compact","full") or not all(
            k in fields for k in ("pot.total", "pot.collected", *(f"seat.{n}.bet" for n in range(1,10)))):
        return
    if fields["seat.1.bet"].value is not None:
        return
    compact = geometry=="compact"
    upper, lower = (h.COMPACT_TOTAL,h.COMPACT_BASE) if compact else (h.TOTAL,h.BASE)
    top, bottom = h.crop(frame,upper), h.crop(frame,lower)
    original = (fields["pot.total"].value,fields["pot.collected"].value)
    total = line(top,True,original[0])
    base = line(bottom,False,original[1])
    if total and base and total<base:
        # An inverted pot proves a conflict, not which number is right.
        if plate_value(bottom)!=base:
            base = None
        if plate_value(top)!=total:
            total = None
        if total and base:
            total = base = None
    if (total,base)==original:
        return
    bets = None
    if total and (base is not None or original[1] is not None):
        rects = h.COMPACT_WAGERS if compact else h.WAGERS
        rows = [evidence._wager_candidates(h.crop(frame,rect),compact) for rect in rects]
        if base is None and compact and plate_value(top)==total:
            result = covered_base(bottom,total,rows)
            if result:
                base,bets = result
        elif base is not None:
            bets = h.reconcile_wagers(total,base,rows)
        if bets:
            for seat, (bet,rect) in enumerate(zip(bets,rects),1):
                fields[f"seat.{seat}.bet"] = Field(bet,.89,rect,"rechecked_wagers236")
    for key, value in (("pot.total",total),("pot.collected",base)):
        item = fields[key]
        if not bets and item.value is None and value is not None:
            upper_line = key=="pot.total"
            if not complete_line240(top if upper_line else bottom,upper_line,value):
                continue
        if item.value != value:
            fields["original236."+key] = item
            fields[key] = Field(value, .89 if bets else .79 if value else 0., item.roi,
                                "pot_line_rechecked" if value else "pot_line_unconfirmed")
