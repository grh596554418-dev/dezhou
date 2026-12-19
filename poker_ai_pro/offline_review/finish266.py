"""Bounded end-of-hand evidence for nine-seat all-in showdowns."""
from . import handlinks261, review182, route262, settlement262


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _zeros(parts):
    rows = [r for p in parts for r in p["raw"]["observations"] if r.get("stack_candidates")]
    return {i+1:[r["frame"] for r in rows if r["stack_candidates"][i]==0] for i in range(9)}


def eligible(parts,info,receipt):
    final = parts[-1]["raw"]
    return (info["dealt"]==list(range(1,10)) and all(route262.amount(x) and x for x in info["stacks"])
            and len(set(final["terminal_frames"]))>=2 and not parts[-1].get("settlement")
            and not final.get("observed_winner_credit") and receipt.get("status") in ("repeated","unread")
            and any(len(frames)>=2 for frames in _zeros(parts).values()))


def _badge(frame,x,y):
    """Read signed compact captions. Distinguish gold winnings from pale transfers."""
    from ..replay_evidence import (transfer_glyphs,glyph_image,receipt_templates,number_from_glyphs)
    import numpy as np
    parts = transfer_glyphs(frame,x,y)
    if not parts:
        return None
    values = {number_from_glyphs(parts[1:],prefix) for prefix in ("transfer","white","net")}
    values.discard(None)
    if len(values)!=1 or 0 in values:
        return None
    value = values.pop()
    sign = parts[0]
    region = frame[y-29:y-8,x-36:x+36]
    ink = region[region[:,:,2]>140]
    b,g,r = ink.mean(axis=0)
    if 1<=sign.shape[0]<=3 and 4<=sign.shape[1]<=9 and abs(r-b)<35:
        return ("transfer",-value)
    delta = min(float(np.abs(glyph_image(sign)-sample).mean())/255
                for key,sample in receipt_templates().items() if key.startswith("netplus_"))
    if delta<=.13:
        if r-b>45 and g-b>35:
            return ("net",value)
        if abs(r-b)<35:
            return ("transfer",value)
    return None


def _captions(video,indices):
    from ..vision import normalized
    from ..replay_evidence import ACTION_CENTERS
    nets,transfers = {},{}
    for local,_,image,_,_ in review182._frames(video,indices):
        try:
            frame = normalized(image.pil())
        finally:
            image.close()
        # At the bottom seat the compact name and its result sit four pixels lower.
        badges = [_badge(frame,x,y+4*(s==1))
                  for s,(x,y,_) in enumerate(ACTION_CENTERS["compact"],1)]
        for seat,read in enumerate(badges,1):
            if read and read[0]=="net":
                nets.setdefault((seat,read[1]),[]).append(indices[local])
        if all(b and b[0]=="transfer" for b in badges):
            transfers.setdefault(tuple(b[1] for b in badges),[]).append(indices[local])
    _check(len(nets)==1 and len(transfers)==1,"净赢或鱿鱼九席支付未唯一实读")
    (seat,net),nf = next(iter(nets.items()))
    amounts,tf = next(iter(transfers.items()))
    _check(len(nf)>=2 and len(tf)>=2 and max(nf)<min(tf),"净赢和鱿鱼支付帧不连续或顺序冲突")
    return dict(seat=seat,net=net,frames=nf,transfers=list(amounts),transfer_frames=tf)


def _signed(video,receipt,old):
    indices = [r["frame"] for r in old]
    nets = [(s,n) for s,n in enumerate(receipt.get("net") or [],1) if n is not None]
    if receipt["status"]=="unread":
        _check(not nets and receipt.get("tail_frames"),"未读净赢与已有提示冲突")
        result = _captions(video,indices)
    else:
        frames = receipt["frames"]
        _check(len(nets)==1 and len(set(frames))>=2 and set(frames)<=set(indices),"单赢净额缺少同手重复实读")
        seat,net = nets[0]
        result = dict(seat=seat,net=net,frames=frames,transfers=[],transfer_frames=[])
    _check(all(n is None or (s,n)==(result["seat"],result["net"])
               for row in old for s,n in enumerate(row.get("net") or [],1)),"横幅净赢复读冲突")
    return result


def _boundary(group,parts,following,times,landmarks,info,board):
    """Require separate old payment, repeated new ante and new blind observations."""
    nxt,items = following
    first,stop = group["end"],nxt["start"]
    dealer,button = (g["parts"][0]["dealer"] for g in (group,nxt))
    raw = parts[-1]["raw"]
    cap = items[0]["raw"]["capture93"]
    _check(cap["reason"] not in handlinks261.HARD_CUTS and
           not handlinks261.HARD_STOPS.intersection(raw["pending_reasons"]) and
           cap.get("room")==raw["capture93"].get("room") and
           button==route262.after(dealer,info["dealt"])[0] and
           0<stop-first<=120 and times[stop]-times[first]<=15_000_000_000 and
           all(0<b-a<2_000_000_000 for a,b in zip(times[group["start"]:stop],times[group["start"]+1:stop+1])),
           "全下至下一手发生断源、换桌、跳庄或超时")
    unit = info["unit"]
    opening = route262.prepare([r for p in items for r in p["raw"]["observations"]],button,[unit,2*unit])
    balances = opening["stacks"]
    _check(opening["dealt"]==info["dealt"] and all(map(route262.amount,balances)) and
           all(len(set(opening["stack_frames"][str(s)]))>=2 for s in info["dealt"]),
           "未重复实读下一手全部九席")
    ante = [x-unit for x in balances]
    blinds = ante.copy()
    blinds[opening["sb"]-1]-=unit
    blinds[opening["bb"]-1]-=2*unit
    old,paid,debited,posted = [],[],[],[]
    rooms = {cap["room"]} if cap.get("room") else set()
    changed = False
    for i in range(first,stop):
        row = landmarks[i]
        if row.get("room"):
            rooms.add(row["room"])
        _check(row["capture_ns"]==times[i] and row["frame"]==i and
               row["status"] in ("ok","layout_mismatch","table_layout_unconfirmed") and
               row.get("layout") in (None,"compact") and row["dealer"] in (None,dealer,button) and
               not (changed and row["dealer"]==dealer) and not row.get("room_change") and len(rooms)<=1 and
               not row.get("squid_animation") and not row.get("transfers"),"全下收池窗口来源或桌面冲突")
        changed |= row["dealer"]==button
        if row["status"]!="ok":
            _check(row["dealer"] in (None,button) and (row["dealer"] is None or paid),
                   "全下收池遮挡阶段庄位冲突")
            continue
        stacks = row["stack_candidates"]
        if row["dealer"]==dealer:
            _check(row["banner"] is True and not debited and
                   all(not c or c==board[j] for j,c in enumerate(row["board"])),"收池横幅、牌面或庄位冲突")
            if any(row["board"]):
                _check(not paid,"收池后再次出现旧牌面")
                old.append(row)
            else:
                _check(len(stacks)==9 and stacks.count(None)<=1 and
                       all(x is None or x==b for x,b in zip(stacks,balances)),"结算后余额与下一手冲突")
                paid.append(row)
        elif row["banner"] is True:
            _check(paid and not posted and stacks==ante and not any(row["board"]),"新手九席前注未闭合")
            debited.append(i)
        else:
            _check(row["dealer"]==button and row["banner"] is False and len(debited)>=2 and
                   not any(row["board"]) and stacks==blinds,"新手盲注重验不通过")
            posted.append(i)
    _check(set(raw["terminal_frames"])<={r["frame"] for r in old} and paid and posted and
           any(landmarks[i]["dealer"]==button for i in debited),"未见独立收池、前注和盲注帧")
    return old,dict(number=nxt["number"],frames=[r["frame"] for r in paid]+debited+posted,
                    balances=balances,paid=paid[-1]["stack_candidates"],ante_frames=debited,
                    blind_frames=posted,opening=opening["opening"],stack_frames=opening["stack_frames"],
                    digests=[p["content_hash"] for p in items])


def _payout(hand,start,boundary,caption,insurance,zeros,old,prepayment):
    """The transcript is already closed. Never infer a wager or premium from a difference."""
    seat = hand["winner"]
    end,paid = boundary["balances"],boundary["paid"]
    _check(seat==caption["seat"] and hand["showdown"] and not hand["undealt"] and
           paid[seat-1]==end[seat-1] and hand["net"]>0 and caption["net"]>0,
           "赢家、派彩或净赢不明确")
    hand = dict(hand,displayed_net=caption["net"],poker_net=hand["net"])
    premium = insurance.get("premium",0)
    _check(hand["net"]-caption["net"]==premium,"实读净赢与实读保费不符")
    if insurance:
        _check(insurance["seat"]==seat and premium>0 and
               sum(p["amount"] for p in insurance["receipts"])==premium and
               all(p["seat"]==seat for p in insurance["receipts"]),"投保人或保费冲突")
        hand.update(insurance_seat=seat,insurance_premium=premium,
                    stack_credit_after_insurance=hand["payout"]-premium)
    transfers = caption["transfers"]
    if transfers:
        rewards = {str(i):v for i,v in enumerate(transfers,1) if v>0}
        losses = {str(i):-v for i,v in enumerate(transfers,1) if v<0}
        _check(len(transfers)==9 and len(rewards)==8 and len(losses)==1 and sum(transfers)==0 and
               str(seat) in rewards,"鱿鱼九席支付不守恒")
        hand.update(squid_credits=rewards,squid_debits=losses,squid_debit_observed=True)
    stacks = dict(enumerate(start,1))
    ledger,_,refunds,allins = settlement262._route(hand,stacks,*hand["blinds"])
    _check(allins and all(s==seat for s,_ in refunds),"未见全下或退回归属不明")
    wagers = ledger.balances("blind","wager")
    before = [x-hand["ante"]-wagers[s] for s,x in stacks.items()]
    _check(len(prepayment)==9 and prepayment[seat-1]==before[seat-1] and
           all(x is None or x==b for x,b in zip(prepayment,before)) and
           all(x is None or x==b for row in old for x,b in zip(row["stack_candidates"],before)),
           "收池前后手与行动账本冲突")
    allin_seats = {a["seat"] for a in allins}
    _check(any(len(set(zeros.get(s,[])))>=2 for s in allin_seats),"全下席未重复清零")
    topups = {}
    for s in allin_seats:
        if s!=seat and end[s-1] and not transfers:
            _check(len(set(zeros[s]))>=2 and before[s-1]==prepayment[s-1]==0 and paid[s-1]==end[s-1]
                   and all(s!=t for t,_ in refunds),"非赢家补码缺少清零、实收或退回证据")
            topups[str(s)] = paid[s-1]
    if topups:
        hand["between_hands"] = topups
    proof = settlement262.validate(hand,start,end)
    return hand,proof


def resolve(video,state,group,parts,times,clocks,auxiliary,landmarks,info,stop,following,receipt):
    from . import insurance266,runout266
    args = video,state,group,parts,times,clocks,auxiliary,landmarks,info,stop
    _check(eligible(parts,info,receipt) and following[0]["start"]==stop,"不具备全下复核条件")
    run = runout266.resolve(*args)
    evidence = run["evidence"]
    candidates = run["hands"]
    _check(candidates and all(h["board"]==candidates[0]["board"] and h["streets"]==candidates[0]["streets"]
           for h in candidates),"全下牌面或行动不唯一")
    old,boundary = _boundary(group,parts,following,times,landmarks,info,candidates[0]["board"])
    caption = _signed(video,receipt,old)
    observed = parts[-1]["raw"].get("observed_winner_net")
    _check(not observed or all(caption[k]==observed[k] for k in ("seat","net")),"原始赢家证据冲突")
    winners = [h for h in candidates if h["winner"]==caption["seat"]]
    _check(len(winners)==1,"实读赢家与行动、主边池不符")
    insurance = insurance266.resolve(*args)
    zeros = _zeros(parts)
    last = parts[-1]["raw"]["observations"][-1]
    before = evidence.get("prepayment",last["stack_candidates"])
    hand,proof = _payout(winners[0],info["stacks"],boundary,caption,insurance,zeros,old,before)
    frames = sorted({*caption["frames"],*caption["transfer_frames"],*insurance.get("frames",[]),
                     *[i for s in hand.get("between_hands",{}) for i in zeros[int(s)]]})
    return dict(hand=hand,proof=proof,boundary=boundary,route=run["route"],
                classic_squid=run.get("classic_squid",evidence.get("classic_squid")) is True,
                evidence=dict(caption=caption,insurance=insurance,runout=evidence,frames=frames,
                              prepayment=before,zero_frames={str(k):v for k,v in zeros.items() if v}))

