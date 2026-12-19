"""Recheck ends of stack plates cut by moving cards or fold shading."""
from collections import defaultdict
import cv2
import numpy as np
from .h5_stacks import stack_boxes, _plate, _glyphs, match_stack
from .observation import Field


def complete(plate, centre):
    # Include three extra rows above and below the nominal plate. Require
    # real glyphs over the full extent, never reconstruct a missing digit.
    votes = defaultdict(set)
    for dy in (0,3,6):
        gray, low, high = _plate(plate[dy:dy+23])
        if high-low<32:
            continue
        for level in (.28,.36,.42,.52,.56,.59,.62,.65,.68,.71,.74):
            cutoff = round(low+level*(high-low))
            glyphs = _glyphs(gray,cutoff)
            if len(glyphs)<3:
                continue
            mask = cv2.inRange(gray,cutoff,255)
            mask[:3] = mask[-3:] = 0
            boxes = [(x,x+w) for x,y,w,h,a in cv2.connectedComponentsWithStats(mask)[2][1:]
                     if 9<=h<=15 and 2<=w<=11 and 11<=a<=110]
            if abs((min(boxes)[0]+max(boxes)[1])/2-centre)>2.5:
                continue
            number = match_stack(glyphs)
            if number and len(str(number)) == len(glyphs):
                votes[number].add(cutoff)
    if votes:
        longest = max(len(str(n)) for n in votes)
        choices = [n for n in votes if len(str(n))==longest]
        if len(choices)==1 and len(votes[choices[0]])>=3:
            return choices[0]


def check(frame, geometry, fields):
    for seat,(x,y,r,b) in enumerate(stack_boxes(geometry),1):
        if not 4<=seat<=7:
            continue
        prefix = f"seat.{seat}."
        keys = [prefix+k for k in ("stack","stack_candidate","stack_supplement")]
        amounts = [fields[k].value for k in keys if k in fields and fields[k].value is not None]
        if not amounts:
            continue
        region = frame[y:b,x:r]
        red = np.count_nonzero(region[:,:,2].astype(np.int16)-region[:,:,1]>45)>=48
        if not red:
            gray = cv2.cvtColor(region,cv2.COLOR_BGR2GRAY)
            if np.max(gray[5:18,10:49])>180:
                continue
            vertical = np.any(np.count_nonzero(gray[:,9:50]>100,axis=0)>15)
            if not vertical and not (geometry=="full" and seat in (4,7)
                                     and np.count_nonzero(gray[20:,8:51]>100)>=4):
                continue
        centre = (26 if seat==4 else 28) if geometry=="full" else 29.5
        number = complete(frame[y-3:b+3,x:r],centre)
        if number is not None:
            if len(str(number))<max(len(str(n)) for n in amounts):
                number = None
            elif red and number<1000 and number in amounts:
                # Three visible glyphs can all match while the leading
                # or trailing digit is hidden behind a card edge.
                number = None
        if not red and not vertical and number is None:
            continue
        reason = ("stack_complete_plate238" if number is not None else
                  "stack_plate_red_occlusion" if red else "stack_plate_edge_occlusion")
        for k in keys:
            if k in fields:
                fields[k] = Field(number,.88 if number is not None else 0.,fields[k].roi,reason)
        if number is None:
            fields.pop(prefix+"not_dealt",None)
