"""Match an isolated call caption to its later, independently observed debit."""


def _amount(n):
    return type(n) is int and n>=0


def _same(row,caption):
    if any(row.get(k)!=caption.get(k) for k in
           ("street","board","dealer","room","table","epochs230","identity230")):
        return False
    return (not any(row.get(k) for k in ("room_change","transfers","banner","squid_animation",
                                          "departed_contributions","exclude230","occlusion_start"))
            and len(row.get("stack_candidates") or ())==9
            and len(row.get("action_labels") or ())==9)


def resolve(rows,event):
    """Return a new action on success. A missing value is never zero or a license to guess."""
    if (event.get("kind")!="call" or event.get("basis")!="action_text" or
            event.get("amount") is not None or event.get("money_frame") is not None or
            not _amount(event.get("seat")) or not 1<=event["seat"]<=9 or
            not _amount(event.get("frame"))):
        return event
    positions=[j for j,r in enumerate(rows) if r.get("frame")==event["frame"]]
    if len(positions)!=1 or not positions[0]:
        return event
    j=positions[0]
    prior,current=rows[j-1],rows[j]
    actor=event["seat"]-1
    bets=current.get("contributions")
    pot=current.get("pot")
    if (not _same(current,current) or not _same(prior,current) or
            current.get("street")!=event.get("street") or current.get("board") is None or
            not _amount(prior.get("frame")) or not 0<current["frame"]-prior["frame"]<=12 or
            not _amount(pot) or pot!=current.get("pot_display_candidate") or
            len(bets or ())!=9 or not all(map(_amount,bets)) or sum(bets)>pot or
            any(prior.get(k)!=current.get(k) for k in
                ("contributions","pot","pot_display_candidate","stack_candidates"))):
        return event
    stacks=current["stack_candidates"]
    labels=current["action_labels"]
    before=prior["action_labels"]
    high=max(bets)
    due=high-bets[actor]
    if (labels[actor]!="call" or before[actor] is not None or due<=0 or
            not all(map(_amount,stacks)) or stacks[actor]<=due or
            any(a!=b for s,(a,b) in enumerate(zip(labels,before)) if s!=actor) or
            any(n<high and labels[s]!="fold" for s,n in enumerate(bets) if s!=actor) or
            not any(n==high and labels[s]!="fold" for s,n in enumerate(bets))):
        return event
    paid=list(bets)
    paid[actor]=high
    credited=[]
    last=current
    # Bound the search by consecutive capture frames, not the number of
    # compressed samples. A caption can disappear, but no new one may begin.
    for r in rows[j+1:j+7]:
        if (not _same(r,current) or r.get("frame")!=last["frame"]+1 or
                any(a and a!=b for a,b in zip(r["action_labels"],last["action_labels"]))):
            return event
        if "capture_ns" in r or "capture_ns" in last:
            if (not _amount(r.get("capture_ns")) or not _amount(last.get("capture_ns"))
                    or not 0<r["capture_ns"]-last["capture_ns"]<2_000_000_000):
                return event
        last=r
        seen=r["stack_candidates"]
        if any(a!=b for s,(a,b) in enumerate(zip(seen,stacks)) if s!=actor):
            return event
        displayed=r.get("pot_display_candidate")
        if not _amount(displayed) or r.get("pot") not in (None,displayed):
            return event
        committed=r.get("contributions")
        if not credited and displayed==pot:
            if committed!=bets or seen[actor] not in (None,stacks[actor]):
                return event
            continue
        if (displayed!=pot+due or seen[actor]!=stacks[actor]-due or
                (committed is not None and list(committed) not in (paid,[0]*9))):
            return event
        credited.append(r["frame"])
        if len(credited)>=2 and r.get("pot")==displayed and committed is not None:
            return dict(event,basis="deferred_call265",amount=due,street_total=high,
                        prior_money_frame=current["frame"],money_frame=credited[0],
                        stack_frames=[current["frame"],*credited],
                        delay265=dict(caption=current["frame"],previous=prior["frame"],
                                      confirmation=r["frame"],stack=[stacks[actor],seen[actor]],
                                      pot=[pot,displayed],basis="action_text"))
    return event
