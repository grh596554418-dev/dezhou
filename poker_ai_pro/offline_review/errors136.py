"""Index suspect frames in existing recordings. No image or identity copy."""
from math import isfinite

MONEY = ("pot.total","pot.collected",*(f"seat.{s}.{key}" for s in range(1,10)
                                        for key in ("bet","stack")))


def classify(obs,state,audit,*,isolated=False,expired=False):
    reasons = []
    if state.status in ("table_rules_conflict","squid_eligibility_conflict"):
        reasons.append("rules" if state.status=="table_rules_conflict" else "eligibility")
    if isolated:
        reasons.append("frozen")
    if expired:
        reasons.append("expired")
    if obs.status!="ok" or state.status!="ok":
        reasons.append("unconfirmed")
    if getattr(state,"money_conflict",None) or (audit or {}).get("pot",{}).get("status")=="conflict":
        reasons.append("money_conflict")
    if (audit or {}).get("gap_reason"):
        reasons.append("capture_gap")
    if (audit or {}).get("blocked_reason"):
        reasons.append("ledger_blocked")
    if state.hero_to_act is True and (getattr(state,"pot",None) is None or
                                     getattr(state,"contributions",None) is None):
        reasons.append("missing_money")
    return reasons


def collect(panel,obs,state,audit,*,isolated=False,expired=False):
    """Called only after recording.capture; frame index is zero-based in video.mp4."""
    recording = panel.recording
    ref = recording.count-1
    if ref<0 or type(obs.capture_ns) is not int:
        return
    from . import round157
    round157.collect(panel,obs,state,audit,isolated)
    reasons = classify(obs,state,audit,isolated=isolated,expired=expired)
    if not reasons:
        panel._last136 = None
        return
    missing = []
    for key in MONEY:
        field = obs.fields.get(key)
        if (field is None or type(field.value) is not int or field.value<0 or
                type(field.confidence) not in (int,float) or not isfinite(field.confidence)
                or not .78<=field.confidence<=1):
            missing.append(key)
    signature = (recording.video,tuple(reasons),tuple(missing),state.street,state.hero_to_act is True)
    prior = getattr(panel,"_last136",None)
    if prior and prior[0]==signature and 0<=obs.capture_ns-prior[1]<2_000_000_000:
        return
    street = state.street if state.street in ("preflop","flop","turn","river") else None
    row = dict(schema=136,video="video.mp4",recorded_frame=ref,capture_ns=obs.capture_ns,
               street=street,to_act=state.hero_to_act is True,reasons=reasons,missing=missing)
    panel.latency_stream.submit(recording.video.with_name("errors136.jsonl"),row)
    panel._last136 = signature,obs.capture_ns
