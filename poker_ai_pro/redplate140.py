"""Reject a large red obstruction crossing the digit area of a compact stack."""
import cv2
import numpy as np

from .h5_stacks import stack_boxes
from .observation import Field


def covered(region):
    if region.shape!=(23,59,3):
        return False
    # H5 normalized BGR. A card back covers several adjacent text rows.
    if cv2.countNonZero(cv2.inRange(region,(0,0,110),(160,160,255)))<72:
        return False
    b,g,r = cv2.split(region.astype(np.int16))
    mask = ((r>110)&(r>b+50)&(r>g+50)).astype(np.uint8)
    for x,y,w,h,area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (area>=72 and w>=8 and h>=10 and x<47 and x+w>12
                and y<15 and y+h>8 and mask[5:18,13:46].sum()>=24):
            return True
    return False


def _clipped199(region, first, second):
    """A fold ribbon can join the rightmost digit to the edge of the plate."""
    if (region.shape != (23,59,3) or type(first) is not int or type(second) is not int
            or first == second or not str(first).startswith(str(second))):
        return False
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    background, high = np.percentile(gray[4:-4,6:-6], (50,98))
    if high-background < 32:
        return False
    for level in (.42,.52):
        mask = cv2.inRange(gray, round(background+level*(high-background)), 255)
        mask[:3] = mask[-3:] = 0
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        if not any(y == 3 and 30 <= x < 47 and x+w == 59
                   and h >= 13 and area >= 60 for x,y,w,h,area in stats):
            return False
    return True


def invalidate(frame,fields):
    for seat,(x,y,r,b) in enumerate(stack_boxes("compact"),1):
        prefix = f"seat.{seat}."
        keys = [prefix+k for k in ("stack","stack_candidate","stack_supplement")]
        if not any(fields.get(k) and fields[k].value is not None for k in keys):
            continue
        region = frame[y:b,x:r]
        red = covered(region)
        if red or _clipped199(region, getattr(fields.get(keys[0]), "value", None),
                              getattr(fields.get(keys[1]), "value", None)):
            reason = "stack_plate_red_occlusion" if red else "stack_plate_edge_occlusion"
            for key in keys:
                if key in fields:
                    fields[key] = Field(roi=fields[key].roi, reason=reason)
            fields.pop(prefix+"not_dealt",None)
