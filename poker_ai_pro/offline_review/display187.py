"""Display-only history. Store captions with absolute screen deadlines, never observations."""
from dataclasses import dataclass

LEGEND = "灰色为上次确认值（最多保留 2 秒），不参与当前建议 · 带?为待核读数"
GREY = "#696F77"
FIELDS = ("bet", "stack", "squid")
POT = (0,"pot")
COUNTER = (0,"counter")
MAX_AGE = 2_000_000_000


@dataclass(frozen=True)
class Caption:
    text: str
    stamp: int
    until: int
    direct_frame: str = None
    street: str = None


def _direct_amount(item, frame):
    value = item.get("value")
    return (frame is not None and item.get("status") == "known" and item.get("source") == "frame"
            and item.get("frame") == frame == item.get("evidence")
            and type(value) is int and value >= 0 and not item.get("held")
            and not item.get("prior_contribution") and (item.get("raw") or {}).get("value") == value)


class DisplayHistory:
    def __init__(self, labels, clock):
        self.labels = labels
        self.clock = clock
        self.saved = {}
        self.grey = set()
        self.missing202 = {}
        self.names = {}
        self.digits189 = {}
        self.hand = None
        self.street = None
        self.stamp = self.until = None
        self.candidate = self.settled = False
        self.independent_until = None

    def shade(self, key, on):
        if (key in self.grey) == on:
            return
        if on:
            self.grey.add(key)
        else:
            self.grey.discard(key)
        label = self.labels.get(key)
        if label is not None:
            label.configure(foreground=GREY if on else "")

    def discard(self, key):
        self.missing202.pop(key, None)
        self.saved.pop(key, None)
        self.shade(key, False)

    def clear(self):
        for key in tuple(self.grey):
            self.shade(key, False)
        self.saved.clear()
        self.missing202.clear()
        self.names.clear()
        self.digits189.clear()
        self.hand = self.street = self.stamp = self.until = None
        self.candidate = self.settled = False
        self.independent_until = None

    def expire(self, now):
        expired = [k for k,c in self.saved.items() if now >= c.until]
        for key in expired:
            self.discard(key)
        return expired, min((c.until for c in self.saved.values()),default=None)

    def begin(self, boundary, stamp, expiry):
        self.independent_until = None
        hand = tuple(boundary[:3])
        if self.hand and hand != self.hand:
            self.clear()
        if boundary[3] != self.street:
            self.drop_wagers()
        self.hand, self.street = hand,boundary[3]
        self.stamp, self.until = stamp, expiry
        self.candidate = False

    def independent(self, stamp, deadline):
        """An unbound frame is visible only until replaced or explicitly expired."""
        self.clear()
        self.stamp = stamp
        self.independent_until = deadline

    def drop_wagers(self):
        self.missing202.clear()
        self.digits189.clear()
        for key in tuple(self.saved):
            if key[1] in ("pot","bet"):
                self.discard(key)

    def forget(self, seat):
        for name in FIELDS:
            self.discard((seat,name))
        self.names.pop(seat,None)
        self.digits189.pop(seat,None)

    def seat(self, seat, label, vacant):
        if vacant or (label and self.names.get(seat,label) != label):
            self.forget(seat)
        if label and not vacant:
            self.names[seat] = label

    def previous(self, key, fallback):
        old = self.saved.get(key)
        if old is None or not old.text:
            self.discard(key)
            return fallback
        self.shade(key,True)
        return old.text

    def amount202(self, key, item, source, frame):
        """After a short gap, require both direct digit reads to agree.

        Never change the stabilizer, feed a caption back to analysis, or
        renew a deadline from the gap itself. The current read stands alone.
        """
        missed = self.missing202.pop(key, None)
        old = self.saved.get(key)
        if (old is None or old.direct_frame is None or old.street != self.street
                or self.independent_until is not None or not self.hand or not self.street
                or item.get("status") != "unknown" or source.get("source") != "frame"
                or old.stamp >= self.stamp or self.clock() >= old.until
                or source.get("frame") != frame or source.get("held") or source.get("prior_contribution")):
            return item
        if (source.get("status") == "unknown" and source.get("value") is None
                and (source.get("raw") or {}).get("value") is None and frame != old.direct_frame):
            self.missing202[key] = frame, self.stamp
        elif (missed and missed[1] < self.stamp and frame not in (missed[0], old.direct_frame)
              and _direct_amount(source, frame) and str(source["value"]) == old.text):
            return source
        return item

    def caption(self, key, item, text, *, frame=None):
        if (item.get("source")=="pixels195" and item.get("value")==0
                and self.independent_until is None and self.hand and self.street):
            # Visibly empty chip area with a unique same-frame reconciliation.
            self.saved[key] = Caption(text, self.stamp, self.until)
            self.shade(key,False)
            return text
        if item.get("source") in ("digits189","pixels195","pot191","squid218"):
            # Deadline only. Never carry an estimate as a confirmed caption.
            self.discard(key)
            if self.until is not None:
                self.saved[key] = Caption("", self.stamp, self.until)
            return text
        # No held ledger entry, provisional digit or repaired badge can become
        # an independent last-known value. The original frame remains untouched.
        if item.get("status") != "known" or item.get("value") is None or item.get("held"):
            return self.previous(key,"—")
        if item.get("prior_contribution") or item.get("source") in ("squid86","squid101"):
            self.discard(key)
            return text
        if self.independent_until is not None:
            return text
        direct = frame if key[1] in ("bet","stack") and _direct_amount(item, frame) else None
        self.saved[key] = Caption(text,self.stamp,self.until,direct,self.street)
        self.shade(key,False)
        return text
