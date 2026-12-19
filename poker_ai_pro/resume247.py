"""Bridge only a continuously captured overlay over the same pending decision."""
from .reveal208 import read, chips, balances, confirmed, _valid_row
from .hero60 import COVERED


class ResumedRoute(tuple):
    """Preserve all original action evidence, with the frame pair for display revalidation."""


def same_action(samples, prior_epochs, epochs):
    if (not 3<=len(samples)<=10 or not epochs or tuple(epochs)!=prior_epochs
            or len(epochs)!=10):
        return None
    _,first,left=samples[0]
    _,last,right=samples[-1]
    if (not left.hand_id or left.hero_to_act is not True or not left.hero_cards or not left.dealer
            or any(len(v or ())!=9 for v in (left.seats,left.stacks,right.seats,right.stacks,left.squid_owners))
            or type(left.squid_remaining) is not int or left.squid_remaining<=0
            or left.visible_cards is None or first.calibration_id!=last.calibration_id
            or any(getattr(left,k)!=getattr(right,k) for k in
                   ("hand_id","dealer","street","hero_cards","visible_cards","table_id","actor",
                    "hero_to_act","pot","contributions","squid_remaining","squid_owners",
                    "folded217","all_in220"))
            or any(type(o.capture_ns) is not int or not o.calibration_id for _,o,_ in samples)
            or any(j!=i+1 or not 0<b.capture_ns-a.capture_ns<2_000_000_000
                   for (i,a,_),(j,b,_) in zip(samples,samples[1:]))):
        return None
    expected = left.visible_cards+(False,)*(5-len(left.visible_cards))
    values = chips(first)
    labels = read(first,"hand.action_labels")
    live = {i for i in range(1,10) if i not in left.folded217 and left.seats[i-1] is True}
    if (not confirmed(values) or values[0]!=left.pot or values[2]!=left.contributions
            or not labels or len(labels)!=9 or 1 not in live or 1 in left.all_in220
            or len(live)<2 or left.actor not in (None,1)
            or any(v is None or right.seats[i-1]!=v for i,v in enumerate(left.seats,1) if i not in left.folded217)
            or any(type(left.stacks[s-1]) is not int for s in live)):
        return None
    for _,o,state in samples:
        if (o.source_id!=first.source_id or state.evidence!=o.frame_id
                or o.calibration_id.rsplit(":",1)[0]!=first.calibration_id.rsplit(":",1)[0]
                or read(o,"dealer")!=left.dealer or read(o,"table_id")!=left.table_id
                or tuple(read(o,f"board.{i}") for i in range(1,6))!=expected
                or any(read(o,k) for k in ("identity.room_change","hand.external_transfers",
                    "hand.settlement_banner","hand.squid_settlement_animation","hand.side_pot"))
                or any("conflict" in (v.reason or "") for k,v in o.fields.items() if not k.endswith(".name"))):
            return None
        if o is first or o is last:
            if (not _valid_row(o,state) or state.status!="ok" or not state.stacks or not state.seats
                    or read(o,"hero.to_act") is not True or chips(o)!=values
                    or read(o,"hand.action_labels")!=labels or read(o,"hand.auto_play")!=read(first,"hand.auto_play")
                    or tuple(read(o,f"hero.{i}") for i in (1,2))!=left.hero_cards
                    or read(o,"squid.remaining")!=left.squid_remaining
                    or any(state.seats[s-1] is not True or read(o,f"seat.{s}.occupied") is not True
                           or read(o,f"seat.{s}.not_dealt") is True
                           or balances(o)[s-1]!=left.stacks[s-1] or state.stacks[s-1]!=left.stacks[s-1]
                           for s in live)):
                return None
            for s,v in enumerate(left.squid_owners,1):
                raw=o.fields.get(f"squid.seat.{s}")
                if s==1 and v is None and raw and raw.value is None and raw.reason==COVERED:
                    continue
                if v not in ("present","absent") or read(o,f"squid.seat.{s}")!=v:
                    return None
        else:
            # Dimmed cards only corroborate identity. They never supply a missing endpoint.
            if (o.status!="table_layout_unconfirmed" or state.status!=o.status
                    or read(o,"surface") not in (None,"table") or read(o,"hero.to_act") is not None
                    or read(o,"hand.action_labels") is not None or chips(o)!=(None,None,(None,)*9)
                    or any(read(o,f"seat.{s}.occupied") is False or read(o,f"seat.{s}.not_dealt") is True
                           or read(o,f"seat.{s}.bet_candidate") is not None for s in live)
                    or balances(o)!=(None,)*9 or read(o,"squid.remaining") not in (None,left.squid_remaining)
                    or any(read(o,f"squid.seat.{s}") not in (None,v)
                           for s,v in enumerate(left.squid_owners,1))):
                return None
            for i,card in enumerate(left.hero_cards,1):
                f=o.fields.get(f"hero.{i}")
                if not f or f.value!=card or f.reason!="dim_face_rank_and_suit" or not .72<=f.confidence<=1:
                    return None
    return dict(source_frame=first.frame_id,source_ns=first.capture_ns,frame=last.frame_id,capture_ns=last.capture_ns)
