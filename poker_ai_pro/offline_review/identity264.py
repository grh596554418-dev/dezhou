"""Recover only exact, already known identities in sealed compact H5 video."""
from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager

import cv2
import numpy as np

from ..calibration import H5_ENCODED_SIZE, REFERENCE_SIZE
from ..h5_831 import table_geometry
from ..h5_names import name_rect
from ..h5_stacks import CENTERS
from ..replay_evidence import ROOM
from . import continuous176


@contextmanager
def _read(video, count):
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT)!=count:
            raise ValueError("身份核验录像长度不符")
        def get(index):
            if cap.get(cv2.CAP_PROP_POS_FRAMES)!=index and not cap.set(cv2.CAP_PROP_POS_FRAMES,index):
                raise ValueError("身份核验帧不可读")
            ok, img = cap.read()
            if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES)!=index+1 or img.shape!=(*H5_ENCODED_SIZE[::-1],3):
                raise ValueError("身份核验帧不一致")
            return img
        yield get
    finally:
        cap.release()


def _crop(frame,seat):
    # Preserve the white glyphs on the original pixels. A red badge near the
    # edge of the strip is not enough to reject a readable, centred name.
    compact=cv2.resize(frame,REFERENCE_SIZE,interpolation=cv2.INTER_AREA)
    if table_geometry(compact)!="compact":
        return None
    x,y,_,b=ROOM["compact"]
    room=cv2.cvtColor(compact[y:b,x:x+41],cv2.COLOR_BGR2GRAY)
    cx,cy=CENTERS["compact"][seat-1]
    x,y=int(cx*1.5),int((cy-40)*1.5)
    portrait=frame[y-32:y+32,x-32:x+32].copy()
    x,y,_,_=name_rect(seat,"compact")
    x,y=int(x*1.5)+9,int(y*1.5)+(22,14,18,15,13,13,15,18,14)[seat-1]
    ink=np.min(frame[y:y+20,x:x+135],axis=2)
    low=np.median(ink)
    spread=ink.max()-low
    if spread<80 or room.std()<4 or portrait.std()<15:
        return None
    q=np.clip((ink.astype(float)-low)*255/spread,0,255).astype("uint8")
    yy,xx=np.where(q>=110)
    if not 34<=len(xx)<=1080 or abs((int(min(xx))+int(max(xx)))/2-67)>14:
        return None
    return room,portrait,q


def _similar(a,b):
    return float(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0])


def _same(first,other):
    if first is None or other is None:
        return False
    room,pic,name=first
    r,p,n=other
    if _similar(room,r)<.975 or _similar(name,n)<.97:
        return False
    # Folds dim the avatar, put a caption in the middle and expose a card
    # at bottom right. Demand agreement in two unaffected regions.
    zones=(np.s_[:16,:], np.s_[45:,:25])
    return _similar(pic,p)>=.84 or all(
        pic[z].std()>=15 and p[z].std()>=15 and _similar(pic[z],p[z])>=threshold
        for z,threshold in zip(zones,(.82,.76)))


def _clock(times,start,end):
    return all(0<b-a<1_000_000_000 for a,b in zip(times[start:end],times[start+1:end+1]))


def _repeat(scan):
    votes={}
    for seat,i,name,low,avg,glyph in scan:
        if low>=70 and avg>=73 or glyph:
            votes.setdefault(name,set()).add(i)
    if len(votes)==1:
        name,indices=next(iter(votes.items()))
        if len(indices)>=3:
            return name,sorted(indices)


def _companion(video,state,cache,seat,times,indices,crops,name,reader):
    # Secondary frames at the same capture time are corroboration only. They
    # never count as additional physical votes or replace the main frame IDs.
    key=(video,state["video_sha256"],state["frames_sha256"])
    if cache.get("key264")!=key:
        seal=continuous176.verify(video,state)
        clocks=list(continuous176.rows(video)) if seal else []
        cache.update(key264=key,seal264=seal,clocks264=clocks,ns264=[r[0] for r in clocks])
    if not cache["seal264"]:
        return []
    ns=cache["ns264"]
    paired=[bisect_left(ns,times[i]) for i in indices]
    if not all(k<len(ns) and ns[k]==times[i] for k,i in zip(paired,indices)):
        return []
    clocks=cache["clocks264"][paired[0]:paired[-1]+1]
    if not all(q[1]==p[1]+1 and q[2:]==p[2:] and 0<q[0]-p[0]<1_000_000_000
               for p,q in zip(clocks,clocks[1:])):
        return []
    with _read(video.with_name(continuous176.MOVIE),len(ns)) as get:
        other=[_crop(get(k),seat) for k in paired]
    if not all(_same(crops[i],c) for i,c in zip(indices,other)):
        raise ValueError("主辅录像身份不符")
    match=_repeat(reader([(seat,k,c[2]) for k,c in zip(paired,other)],2,
                         "eng" if name.isascii() else "chi_sim"))
    if match and match[0]!=name:
        raise ValueError("主辅录像姓名冲突")
    return paired if match else []


def _anchor(rows,times,seat,start,stop,name):
    # A manual correction belongs to its own frame. It can corroborate only
    # the same spelling already read multiple times in this hand.
    for edge,direction in ((stop,1),(start,-1)):
        for d in range(1,97):
            i=edge+direction*d
            if i<0 or i>=len(times) or abs(times[i]-times[edge])>10_000_000_000:
                break
            item=rows[i][1][seat-1]
            if item["manual"]:
                if (item["name"] or item["raw"])!=name:
                    return None
                return i,edge,direction


def _rescue(video,state,cache,rows,times,seat,start,stop,note,directory,reader):
    if note["basis"]!="unconfirmed" or note["manual"] or note["known"] or stop-start<10:
        return
    if not _clock(times,start,stop):
        return
    previous=note["ocr"]
    english=any(n.isascii() and n in directory for n in previous)
    opening=[start+d for d in (2,6,10,18,36) if start+d<=stop]
    if any(times[j]-times[i]<150_000_000 for i,j in zip(opening,opening[1:])):
        return
    with _read(video,len(times)) as get:
        crops={i:_crop(get(i),seat) for i in opening}
        chosen=[i for i in opening if _same(crops[opening[0]],crops[i])]
        if len(chosen)<3:
            return
        samples=[(seat,i,crops[i][2]) for i in chosen]
        scan=reader(samples,2,"eng" if english else "chi_sim")
        match=_repeat(scan)
        if match:
            name,indices=match
            if name not in directory:
                return
            # Never use case folding to choose between actual database names.
            # A single different script guess cannot overrule repeated exact
            # readings, but any competing known or repeated strong name vetoes.
            if any(n!=name and (n in directory or sum(
                    lo>=70 and avg>=73 or glyph for lo,avg,glyph in hits.values())>=2)
                   for n,hits in previous.items()):
                return
            paired=[] if previous else _companion(video,state,cache,seat,times,indices,crops,name,reader)
            return name,dict(basis="seat_repeated264",frames=indices,continuous=paired,recrop=scan)

        # If one glyph is too weak, look only for an exact manual anchor,
        # with *every* intervening frame checked across the boundary.
        candidates=[n for n,hits in previous.items() if len(hits)>=2 and n in directory]
        if len(candidates)!=1 or len(previous)!=1:
            return
        name=candidates[0]
        if len({i for _,i,n,*_ in scan if n==name})<3 or any(n!=name for _,_,n,*_ in scan):
            return
        anchor=_anchor(rows,times,seat,start,stop,name)
        if not anchor:
            return
        at,edge,direction=anchor
        lo,hi=sorted((edge-direction*10,at))
        if not _clock(times,lo,hi):
            return
        trusted=_crop(get(at),seat)
        if not trusted or not any(_same(trusted,crops[i]) for i in chosen):
            return
        edge_samples=[]
        for i in range(lo,hi+1):
            c=_crop(get(i),seat)
            item=rows[i][1][seat-1]
            observed=item["name"] or item["raw"]
            if (not _same(trusted,c) or observed!=name and (item["manual"] or observed in directory)):
                return
            if i in (edge-direction*10,edge-direction*6,edge-direction*2):
                edge_samples.append((seat,i,c[2]))
        proof=reader(edge_samples)
        if len({i for _,i,n,*_ in proof if n==name})!=3 or any(n!=name for _,_,n,*_ in proof):
            return
        return name,dict(basis="seat_continuity264",frames=sorted(set(chosen+[x[1] for x in proof])),
                         anchor=at,verified_interval=[lo,hi],recrop=scan+proof)


def supplement(video,state,cache,rows,times,start,stop,result,directory,reader):
    if not state.get("sealed") or not result["missing"]:
        return
    proposed={}
    for seat in result["missing"]:
        try:
            proposal=_rescue(video,state,cache,rows,times,seat,start,stop,result["evidence"][seat],
                             directory,reader)
            if proposal:
                proposed[seat]=proposal
        except (OSError,KeyError,ValueError,cv2.error):
            continue
    counts=Counter(result["canonical"].values())
    counts.update(directory[n] for n,_ in proposed.values())
    for seat,(name,evidence) in proposed.items():
        canonical=directory[name]
        if counts[canonical]==1:
            result["names"][seat]=name
            result["canonical"][seat]=canonical
            result["evidence"][seat].update(evidence)
            result["missing"].remove(seat)
    result["status"]="pending" if result["missing"] else "verified"

