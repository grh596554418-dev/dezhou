"""Read completed compact H5 insurance payments. No amounts come from the ledger."""
from collections import deque
from itertools import groupby
import re

import cv2
import numpy as np

from ..h5_stacks import CENTERS
from .identity264 import _read
from .roster262 import _read_chips


def _check(ok,message):
    if not ok:
        raise ValueError(message)


def _portraits(image):
    # In the spectator layout the bottom avatar is higher than the player controls.
    points=((278,745),*CENTERS["compact"][1:])
    result=[]
    for cx,cy in points:
        x,y=round(cx*1.5),round((cy-40)*1.5)
        result.append(cv2.resize(image[y-43:y+43,x-43:x+43],(52,52)))
    return result


def _customer(icon,faces):
    scores=[float(cv2.minMaxLoc(cv2.matchTemplate(face,icon,cv2.TM_CCOEFF_NORMED))[1])
            for face in faces]
    best,other=sorted(scores,reverse=True)[:2]
    _check(best>=.8 and best-other>=.18,"投保头像无法唯一对应本手座位")
    return scores.index(best)+1,round(best,4)


def _strip(image):
    # Native pixels. A yellow integer follows the caption on the dark receipt.
    # Differentiate the preceding request and completed payment by text, not colour alone.
    crop=image[834:853,393:461]
    b,g,r=cv2.split(crop)
    _,x=np.where((r>130)&(g>100)&(r.astype(np.int16)-b>55))
    paid=(len(x)>=15 and min(x)<=5 and image[824:880,335:548].mean()<=70 and
          np.count_nonzero(image[833:853,338:393].min(2)>105)>=150)
    # A highlight at the right edge is not evidence of another digit.
    # Limit to the input width. Unreadable receipts still fail the OCR vote.
    text=(image[833:853,338:min(460,393+int(max(x))+3),2] if paid else image[859:879,338:432,1])
    return paid,np.pad(text,((0,0),(0,122-text.shape[1]))),image[840:861,288:318].copy()


def _receipt(order,paid,frames,portraits,times):
    _check(len(order)==3 and len(paid)>=3 and order[-1]+1==paid[0],"缺少重复投保凭据")
    ids=[*order,paid[0],paid[len(paid)//2],paid[-1]]
    _check(times[ids[-1]]-times[ids[-3]]>=100_000_000,
           "投保回执采集间隔过短")
    lines=_read_chips([(0,i,frames[i][1]) for i in ids])
    readings={i:name for _,i,name,lo,avg,_ in lines if lo>=80 and avg>=85}
    _check(all(readings.get(i)=="保险购买中" for i in order),"投保前未见连续购买提示")
    names={readings.get(i) for i in ids[-3:]}
    _check(len(names)==1,"同笔投保读数冲突")
    match=re.fullmatch(r"已投保([1-9][0-9]{0,5})",names.pop() or "")
    _check(match,"投保整数字样无法核实")
    votes=[_customer(frames[i][2],observed) for i in ids for observed in portraits.values()]
    seats={s for s,_ in votes}
    _check(len(seats)==1,"保险购买与投保回执头像不一致")
    return dict(seat=seats.pop(),amount=int(match[1]),frames=ids[-3:],order=order,
                portrait_frames=list(portraits),min_similarity=min(q for _,q in votes),
                stamps=[times[i] for i in ids],text=match[0])


def _payments(frames,portraits,times,dealt):
    receipts=[]
    for paid,group in groupby(sorted(frames),key=lambda i:frames[i][0]):
        ids=list(group)
        if not paid:
            continue
        _check(ids==list(range(ids[0],ids[-1]+1)),"无法区分多笔投保")
        order=list(range(ids[0]-3,ids[0]))
        _check(all(i in frames and not frames[i][0] for i in order),"投保前画面缺失")
        receipts.append(_receipt(order,ids,frames,portraits,times))
    if not receipts:
        return {}
    seats={r["seat"] for r in receipts}
    _check(len(seats)==1 and seats<=set(dealt),"投保座位不一致或未发牌")
    return dict(premium=sum(r["amount"] for r in receipts),seat=seats.pop(),
                frames=[i for r in receipts for i in r["frames"]],receipts=receipts)


def resolve(video,state,group,parts,times,clocks,auxiliary,landmarks,info,stop):
    """Only inspect the caller's sealed hand. The caller also checks displayed net and balances."""
    start,end=group["start"],group["end"]
    _check(state["sealed"] and 0<=start<=end<stop<=len(times)==state["total"] and
           all(0<b-a<2_000_000_000 for a,b in zip(times[start:end],times[start+1:end+1])),
           "投保时间轴不连续")
    _check(all(p["raw"]["sha256"]==state["video_sha256"] and
               p["raw"]["capture93"]["frames_sha256"]==state["frames_sha256"] for p in parts),
           "投保录像来源不匹配")
    frames,portraits={},{}
    recent=deque(maxlen=3)
    with _read(video,len(times)) as get:
        for i in range(start,end+1):
            img=get(i)
            if i-start in (0,8,16):
                portraits[i]=_portraits(img)
            candidate=_strip(img)
            if candidate[0]:
                frames.update(recent)
                frames[i]=candidate
            recent.append((i,candidate))
    if frames:
        _check(len(portraits)==3 and max(portraits)<min(frames),"缺少投保前的本手头像")
    return _payments(frames,portraits,times,info["dealt"])
