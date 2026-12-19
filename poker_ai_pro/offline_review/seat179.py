"""Conservative lineup boundaries for recorded H5 games.

A matching nameplate can invalidate a weak OCR vote. It never fills an
identity or rewrites the archive's observed names; conflicts stay conflicts.
"""
from ..replay_cues import nickname_signature
from .identities import SeatIdentity, avatar_match, key, _RIBBONS


def without_ribbons(rows):
    def ribbon(row):
        token=row.name or row.raw
        return token and not row.manual and key("".join(token.split())) in _RIBBONS
    return tuple(SeatIdentity() if ribbon(row) else row for row in rows)


class Seats:
    def __init__(self):
        self.empty={}
        self.arriving={}
        self.occupied=set()
        self.vacated=set()
        self.names={}
        self.strong=set()
        self.ink={}

    def cover(self):
        # Even one masked frame interrupts *consecutive* empty/arrival reads.
        self.empty.clear()
        self.arriving.clear()

    def _replacement(self,seat,occupied):
        if occupied is False:
            self.arriving.pop(seat,None)
            if seat in self.occupied:
                self.empty[seat]=self.empty.get(seat,0)+1
                if self.empty[seat]>=2:
                    self.occupied.remove(seat)
                    self.vacated.add(seat)
        else:
            self.empty.pop(seat,None)
            if occupied is True and seat in self.vacated:
                self.arriving[seat]=self.arriving.get(seat,0)+1
                return self.arriving[seat]>=2
            self.arriving.pop(seat,None)
            if occupied is True:
                self.occupied.add(seat)
        return False

    def observe(self,rows,directory,read,canvas,layout):
        labels=read("hand.action_labels") or ()
        auto=read("hand.auto_play") or ()
        banner=read("hand.settlement_banner") or read("hand.squid_settlement_animation")
        changed=discounted=0
        replacement=False
        for seat,row in enumerate(rows,1):
            prefix=f"seat.{seat}."
            covered=(banner or read(prefix+"stack")==0 or
                     any(len(group)>=seat and group[seat-1] for group in (labels,auto)))
            occupied=None if covered else read(prefix+"occupied")
            if self._replacement(seat,occupied):
                replacement=True
            if not row.name:
                continue
            name=directory.get(row.name,row.name)
            trusted=row.manual or row.name in directory
            old=self.names.get(seat)
            if old!=name:
                ink=nickname_signature(canvas,layout,seat) if canvas is not None else None
                if old:
                    changed+=1
                    if (not trusted and seat not in self.strong and seat not in self.vacated
                            and avatar_match(self.ink.get(seat),ink) is True):
                        discounted+=1
                self.ink[seat]=ink
                self.names[seat]=name
            if trusted:
                self.strong.add(seat)
        if replacement:
            return "reoccupied_seat"
        if changed-discounted>=2:
            return "lineup_changed"
        return None
