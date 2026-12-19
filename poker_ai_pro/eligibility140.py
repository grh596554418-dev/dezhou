"""Veto impossible adjacent nine-player transitions. Never fill a badge."""
from hashlib import sha256
from .squid86 import BADGES,COUNTERS,SEATS,_adjacent,_lineup


class Eligibility:
    def __init__(self,ttl_ns):
        self.ttl = min(ttl_ns,2_000_000_000)
        self.reset()

    def reset(self):
        self.anchor = self.veto = None

    def observe(self,obs,state,audit,ante):
        def read(key):
            f = obs.fields.get(key)
            if f and .78<=f.confidence<=1:
                return f.value
        hand = state.hand_id
        if self.veto and self.veto[0]==hand:
            return self.veto[1]
        self.veto = None
        previous = self.anchor
        owners = [read(f"squid.seat.{s}") for s in SEATS]
        left = read("squid.remaining")
        key = _lineup(obs,state.table_id,read)
        if (not hand or not key or state.status!="ok" or state.evidence!=obs.frame_id or
                not audit or audit.get("reason")!="all_visible" or audit.get("recoveries") or
                type(left) is not int or not 1<=left<=8 or left+owners.count("present")!=8 or
                obs.fields["squid.remaining"].reason not in COUNTERS or
                any(v not in ("present","absent") or obs.fields[f"squid.seat.{s}"].reason not in BADGES[v]
                    for s,v in enumerate(owners,1))):
            self.anchor = None
            return dict(status="unknown",reason="direct_nine_required")
        held = frozenset(s for s,v in enumerate(owners,1) if v=="present")
        token = sha256(repr((key,ante)).encode("utf8")).digest()
        now = obs.capture_ns
        self.anchor = dict(token=token,hand=hand,stamp=now,button=state.dealer,held=held,left=left)
        result = dict(status="direct",holders=sorted(held),remaining=left)
        if (not previous or previous["token"]!=token or not 0<now-previous["stamp"]<self.ttl or
                not _adjacent(previous["hand"],hand,obs.source_id) or
                state.dealer!=(previous["button"]-2)%9+1 or state.street!="preflop" or
                state.hand_start_kind!="opening"):
            return result
        if previous["left"]==1:
            # A completed round can restart. Do not infer a payer or eligibility.
            return dict(result,reason="possible_rollover")
        gained = sorted(held-previous["held"])
        lost = sorted(previous["held"]-held)
        info = dict(result,gained=gained,lost=lost,previous_remaining=previous["left"])
        if lost or len(gained)>1:
            self.anchor = None
            info.update(status="conflict",reason="impossible_holder_transition")
            self.veto = (hand,info)
        else:
            info.update(status="continuous",reason="one_new_holder" if gained else "unchanged")
        return info
