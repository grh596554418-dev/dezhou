"""Offline-only receipt probes. Never turn a masked frame into an OK table."""
import cv2
import numpy as np

from ..calibration import H5_831, H5_ENCODED_SIZE
from ..net160 import _read
from ..observation import Field
from ..replay_cues import (COMPACT_POT, ROOM, TERMINAL, ReplayVision, RoomBoundary,
                           cue_templates, detail, gray_crop, receipt_templates,
                           table_geometry, winner_nets)
from ..replay_evidence import ACTION_CENTERS
from ..vision import normalized, score_template


def _bright(frame, x, y):
    """Same signed glyphs and margins as net160, including the full plus sign."""
    b,g,r=cv2.split(frame[y-29:y-8,x-36:x+36].astype(np.int16))
    yellow=(g>b+15)&(r>b+25)
    if np.count_nonzero(yellow & (r>140))<30:
        return None
    # Compression can join two digits at the default low thresholds.
    # Require three high-contrast reads and reject *any* alternative value.
    values=[_read(yellow & (r>t)) for t in (120,130,140,145,150,155)]
    good={v for v in values if v is not None}
    if len(good)==1 and sum(v is not None for v in values[2:])>=3:
        return good.pop()


def _room(frame):
    x,y,_,bottom=ROOM["compact"]
    lock=detail(gray_crop(frame,(x-17,y,x-2,bottom)))
    if score_template(lock,receipt_templates()["lock_compact"])<.78:
        return None
    return RoomBoundary._ink(frame,"compact")


def _marker(frame):
    region=detail(gray_crop(frame,TERMINAL["compact"]))
    return max(score_template(region,template)
               for template in (COMPACT_POT,cue_templates()["settlement_compact"]))


class CaptionReader:
    """Bind a partial read to an uninterrupted, already observed compact banner."""
    def __init__(self):
        self.reader=None
        self.anchor=None

    def _dealer(self,frame):
        if self.reader is None:
            self.reader=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE))
        fields={}
        self.reader._dealer(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),fields,Field)
        return fields["dealer"].value

    def inspect(self,row,image,canvas):
        i,ns=row["frame"],row["capture_ns"]
        if self.anchor and (i!=self.last+1 or not 0<ns-self.stamp<2_000_000_000):
            self.anchor=None
        self.last,self.stamp=i,ns
        status=row["status"]
        ordinary=(status=="ok" and row["layout"]=="compact" and row["banner"] is True
                  and row["dealer"])
        if (status not in {"ok","layout_mismatch","table_layout_unconfirmed"} or
                row["layout"] not in (None,"compact") or row.get("room_change")
                or row.get("squid_animation") or row.get("transfers")):
            self.anchor=None
            return
        if not self.anchor and not ordinary:
            return
        frame=canvas if canvas is not None else normalized(image)
        ink=_room(frame)
        if not self.anchor:
            # The anchor must be an original complete table observation.
            if ink is None:
                return
            self.anchor=(i,row["dealer"],ink)
            self.clear,self.clear_ns=i,ns
        anchor,dealer,reference=self.anchor
        similarity=float(np.sum(ink*reference,axis=(0,2)).min()) if ink is not None else 0.
        button=row["dealer"] or self._dealer(frame)
        if (button!=dealer or similarity<.98 or
                (i>self.clear+1 and (i-self.clear>3 or ns-self.clear_ns>1_500_000_000))):
            self.anchor=None
            row["caption_stop262"]=True
            return
        score=_marker(frame)
        probe=dict(anchor=anchor,dealer=dealer,room_min=round(similarity,5),score=round(score,5))
        if score<.88:
            # Up to two transitional frames. No amount, stack or action from them.
            if (.50<=score and i-self.clear<=2 and ns-self.clear_ns<=1_500_000_000
                    and not row["pot"] and not any(row["contributions"]) and not row.get("net")):
                row["caption_probe262"]=dict(probe,kind="transition")
            else:
                self.anchor=None
            return
        if not ordinary and (status!="layout_mismatch" or table_geometry(frame)!="compact"):
            self.anchor=None
            return
        self.clear,self.clear_ns=i,ns
        net=list(row["net"] or [None]*9) if ordinary else list(winner_nets(frame,"compact"))
        added=[]
        for seat,(x,y,_) in enumerate(ACTION_CENTERS["compact"]):
            value=_bright(frame,x,y)
            if value is None:
                continue
            if net[seat] is not None and net[seat]!=value:
                probe["conflict"]=True
            elif net[seat] is None:
                net[seat]=value
                added.append(seat+1)
        if not ordinary or added or probe.get("conflict"):
            row["caption_probe262"]=dict(probe,kind="digits" if ordinary else "masked",
                                          bright_seats=added,net=net)
