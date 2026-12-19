"""Same-hand evidence when the central wager button hides the bottom avatar."""
import cv2
import numpy as np
from .observation import Field

KEY='squid.seat.1'
COVERED='bottom_badge_covered_by_controls'
ROOM='hero.badge_room_patch'


def mark(frame, fields, geometry, make):
    if geometry!='compact':
        return
    from .vision import compact_bottom_avatar_visible
    from .h5_831 import compact_bottom_squid_pixels, COMPACT_BOTTOM_HEAD
    room=(264,479,302,491)
    patch=cv2.cvtColor(frame[479:491,264:302],cv2.COLOR_BGR2GRAY)
    fields[ROOM]=make(patch.tobytes().hex(),.8,room,'room_texture_for_continuity_only')
    center=cv2.cvtColor(frame[690:722,260:296],cv2.COLOR_BGR2HSV)
    blue=cv2.countNonZero(cv2.inRange(center,(88,130,130),(120,255,255)))
    turn=fields.get('hero.to_act',Field()).value
    if turn is True or blue>640:
        fields[KEY]=make(None,0,COMPACT_BOTTOM_HEAD,COVERED)
    elif not compact_bottom_avatar_visible(frame):
        # A stack can stay visible while the bottom avatar disappears before
        # the controls arrive. Bare felt cannot establish a negative badge.
        if fields.get(KEY,Field()).value == "absent":
            fields[KEY]=make(None,0,COMPACT_BOTTOM_HEAD,"bottom_avatar_unconfirmed")
    elif turn is False:
        pixels=compact_bottom_squid_pixels(frame)
        value='present' if pixels>=55 else 'absent' if pixels<=10 else None
        fields[KEY]=make(value,.86 if value else 0,COMPACT_BOTTOM_HEAD,'visible_bottom_avatar_badge')


class HeroEvidence:
    def __init__(self):
        self.clear()

    def clear(self):
        self.last=self.key=self.evidence=None

    def update(self, observation, table, hand):
        f=observation.fields
        stamp=observation.capture_ns
        key=(observation.source_id,observation.calibration_id,table,hand)
        field=f.get(KEY,Field())
        if not hand or observation.status!='ok':
            self.clear()
            return
        if key!=self.key or self.last is None or not 0<stamp-self.last<2_000_000_000:
            self.clear()
        self.key,self.last=key,stamp
        room=f.get(ROOM,Field()).value
        if field.reason=='visible_bottom_avatar_badge' and field.confidence>=.78:
            self.evidence=stamp,observation.frame_id,field,room
        elif field.reason!=COVERED:
            self.clear()
        elif self.evidence:
            seen,frame,prior,original=self.evidence
            if stamp-seen>12_000_000_000:
                self.clear()
                return
            if table is None:
                if not original or not room:
                    self.clear()
                    return
                a,b=[np.frombuffer(bytes.fromhex(x),np.uint8).astype(float) for x in (original,room)]
                if min(a.std(),b.std())<3 or np.corrcoef(a,b)[0,1]<.85:
                    self.clear()
                    return
            f[KEY]=Field(prior.value,.81,prior.roi,'covered_bottom_badge_same_hand_from:'+str(frame))
