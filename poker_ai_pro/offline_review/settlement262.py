"""Replay a complete transcript and reconcile seat balances, without writing a DB.

The caller binds names, cards and amounts to the current recording. A balanced
transcript alone cannot identify a player or authorize an import.
"""
import re

from ..history.reviewed import KINDS, PLAYER_SEATS, STREETS, verified_actions
from ..poker_math.cards import validate_cards, showdown_ranks
from ..poker_math.ledger import Action, build_ledger, chips, seat_number
from ..poker_math.settlement import layer_pots
from ..seat_rules import after, blind_seats, raise_increment, reopened


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _map(row, seats):
    out = {}
    for k,v in row.items():
        seat = int(k) if type(k) is str and re.fullmatch("[1-9]", k) else seat_number(k)
        _check(seat in seats and seat not in out, "座位无效、重复或未参局")
        out[seat] = v
    return out


def _nine(sequence):
    _check(isinstance(sequence,(tuple,list)) and len(sequence)==9, "需要九席实测余额")
    return [chips(x) for x in sequence]


def _route(hand, stacks, small, big):
    """Require action order, including reopen rights after a short all-in."""
    button = hand["button"]
    sb,bb = blind_seats(button,stacks)
    active = set(stacks)
    funds = {s:v-small for s,v in stacks.items()}
    actions,feed,allins = [],[],[]
    exceptional = False
    for street,line in zip(STREETS,hand["streets"]):
        _check(len(active)>1, "弃牌收池后出现新街")
        bets = dict.fromkeys(stacks,0)
        acted = {}
        increment = big
        waiting = []
        if street!="preflop":
            waiting = [s for s in after(button,active) if funds[s]]
            if len(waiting)<2:
                # The compact validator has no stack data and otherwise asks
                # for checks on a board running out with nobody able to bet.
                exceptional = True
                waiting = []
        for token in line.split():
            m = re.fullmatch(r"([1-9])([bfcrxt])([1-9][0-9]*)?",token)
            _check(m, f"无法识别行动 {token}")
            s,kind,value = int(m[1]),KINDS[m[2]],int(m[3] or 0)
            _check(s in active and (kind in ("fold","check"))==(value==0),
                   f"行动者或金额不符 {token}")
            high = max(bets.values())
            short = False
            delta = value-bets[s] if kind=="raise" else value
            _check(0<=delta<=funds[s], f"超出后手 {token}")
            semantics = "raise_to" if kind=="raise" else "incremental"
            if len(actions)<2:
                _check(street=="preflop" and kind=="blind" and (s,value)==
                       ((sb,small),(bb,big))[len(actions)],"盲注不符")
            else:
                _check(len(active)>1 and waiting and s==waiting.pop(0) and kind!="blind",
                       f"{street} 行动顺序不符 {token}")
                if kind=="fold":
                    active.remove(s)
                elif kind=="check":
                    _check(bets[s]==high, "面对未跟注金额不能过牌")
                elif kind=="call":
                    _check(delta==min(high-bets[s],funds[s]), f"跟注额不符 {token}")
                    exceptional |= bets[s]+delta < high
                else:
                    _check((kind=="bet")==(high==0) and reopened(s,acted,high,increment),
                           f"下注或重开加注权不符 {token}")
                    waiting = [t for t in after(s,active) if t!=s and funds[t]]
                    _check(waiting, "已无可响应的对手")
                    ceiling = bets[s]+funds[s]
                    short = value-high < increment
                    increment = raise_increment(high,value,increment,ceiling)
                    exceptional |= short
                feed.append(Action(street,s,"wager",value,semantics) if value else Action(street,s,kind))
                acted[s] = bets[s]+delta
            funds[s] -= delta
            bets[s] += delta
            if not funds[s] and value:
                allins.append(dict(seat=s,street=street,total=bets[s],paid=delta,
                                   kind=kind,short=bets[s]<high or short))
            if len(actions)==1:
                waiting = [t for t in after(bb,active) if funds[t]]
            if len(waiting)==1 and bets[waiting[0]]==max(bets.values()) and sum(
                    funds[t]>0 for t in active)==1:
                waiting = []
            actions.append(dict(player=s,street=street,kind=kind,raw_amount=value,amount=delta,
                                semantics=semantics,token=token,provenance="imported"))
        _check(len(actions)>=2 and (len(active)==1 or not waiting), f"{street} 行动未闭合")
    ledger = build_ledger(stacks,sb,bb,feed,closed=True,big_blind=big)
    _check(ledger.closed and not ledger.unresolved and active==set(ledger.active),"账本未闭合")
    refunds = [(e.seat,e.amount) for e in ledger.entries if e.kind=="refund"]
    if not exceptional:
        checked,returns = verified_actions(hand)
        _check(returns==refunds and [a["token"] for a in checked]==[a["token"] for a in actions],
               "行动或退回与账本不符")
        actions = checked
    for i in hand.get("inferred_preflop_actions",[]):
        _check(type(i) is int and 1<=i<=len(actions) and actions[i-1]["street"]=="preflop",
               "翻前推断行动编号无效")
        actions[i-1]["provenance"] = "inferred"
    for i in hand.get("inferred_actions",[]):
        _check(type(i) is int and 1<=i<=len(actions),"推断行动编号无效")
        actions[i-1]["provenance"] = "inferred"
    for key,field in (("all_in","total"),("short_all_in","total"),("all_in_call","paid")):
        if key in hand:
            proof = hand[key]
            seat_number(proof["seat"])
            chips(proof[field],minimum=1)
            _check(any(all(proof[k]==x[k] for k in ("seat","street",field))
                       and (key!="short_all_in" or x["short"] and x["kind"] in ("raise","bet"))
                       and (key!="all_in_call" or x["kind"]=="call") for x in allins),
                   "全下证据与实际后手不符")
    return ledger,actions,refunds,allins


def _payout(hand, pots, active, cards, big):
    gross = [p.gross for p in pots]
    _check(sum(gross)==chips(hand["pot"],minimum=1),"主边池总额不符")
    _check(hand.get("showdown",False) is (len(active)>1),"摊牌人数不符")
    if len(active)>1:
        _check(len(hand["board"])==5,"摊牌未发齐公共牌")
    if len(pots)>1 or "gross_pots" in hand:
        _check([chips(n,minimum=1) for n in hand["gross_pots"]]==gross,"主边池分层不符")
    split = hand.get("payouts") is not None
    _check(hand.get("split",split) is split,"平分标识不符")
    if split:
        paid = _map(hand["payouts"],active)
        _check(len(pots)==1 and len(paid)>=2 and active<=cards.keys()
               and max(paid.values())-min(paid.values())<=1
               and hand.get("winner") is None and hand.get("net") is None
               and not hand.get("squid_awarded"), "平分结算证据不足")
        _check(sorted(paid)==sorted(seat_number(s) for s in hand.get("winners",paid)),"平分赢家不符")
    else:
        paid = {seat_number(hand["winner"]): hand["payout"]}
    payout = sum(chips(v,minimum=1) for v in paid.values())
    difference = hand["pot"]-payout
    _check(chips(hand.get("payout",payout))==payout and
           0<=difference<=min(3*big,(3*hand["pot"]+99)//100),"派彩或收池差额不符")
    if len(pots)>1 or "pot_winners" in hand:
        # Distinct main/side-pot recipients require per-pot payout evidence.
        # A global payout total must never be distributed by assumption.
        winners = [seat_number(s) for s in hand["pot_winners"]]
        _check(len(winners)==len(pots) and len(paid)==1 and set(winners)==set(paid),
               "各池收款人或实发证据不足")
    shown = {s:v for s,v in cards.items() if s in active}
    ranks = showdown_ranks(hand["board"],shown) if shown and len(active)>1 else {}
    for p in pots:
        _check(paid.keys()<=set(p.eligible),"收款人无该池资格")
        visible = ranks.keys() & set(p.eligible)
        if paid.keys()<=visible:
            best = max(ranks[s] for s in visible)
            _check({s for s in visible if ranks[s]==best}==paid.keys(),"已亮手牌与派彩矛盾")
    return paid,difference


def _extras(hand, active, big, allins, paid):
    # Only amounts separately recorded in the transcript can affect balances.
    topups = _map(hand.get("between_hands",{}),PLAYER_SEATS)
    rewards = _map(hand.get("squid_credits",{}),PLAYER_SEATS)
    debits = _map(hand.get("squid_debits",{}),PLAYER_SEATS)
    for v in topups.values():
        chips(v,minimum=1)
    _check(hand.get("squid_debit_observed",False) is bool(debits),"鱿鱼扣款缺少对应证据")
    _check(all(chips(x)==6*big for x in rewards.values()) and
           (not debits or len(debits)==1 and not debits.keys() & rewards.keys() and
            chips(next(iter(debits.values())),minimum=1)==sum(rewards.values())),"鱿鱼支付不符")
    premium = {}
    if "insurance_premium" in hand or "insurance_seat" in hand:
        seat = seat_number(hand["insurance_seat"])
        cost = chips(hand["insurance_premium"],minimum=1)
        _check(allins and seat in active and hand.get("showdown"),"缺少保险归属或全下证据")
        premium[seat] = cost
        if "stack_credit_after_insurance" in hand:
            _check(chips(hand["stack_credit_after_insurance"])==paid.get(seat,0)-cost,"保险到账不符")
    else:
        _check("stack_credit_after_insurance" not in hand,"缺少保费")
    return dict(between_hands=topups,squid_credits=rewards,squid_debits=debits,insurance=premium)


def _validate(hand, stacks_before, balances_after):
    start, end = _nine(stacks_before), _nine(balances_after)
    small,big = hand["blinds"]
    _check(chips(small)==chips(hand["ante"]) and 2*small==chips(big) and big in (4,6),
           "盲注与前注不符")
    missing = [seat_number(s) for s in hand.get("undealt",())]
    _check(len(set(missing))==len(missing),"重复未发牌席")
    stacks = {s:start[s-1] for s in PLAYER_SEATS if s not in missing}
    board = hand["board"]
    cards = _map(hand.get("cards",{}),stacks)
    _check(len(board) in (0,3,4,5) and len(hand["streets"])==max(1,len(board)-1)
           and all(len(pair)==2 for pair in cards.values()),"手牌或公共牌不完整")
    validate_cards([*board,*(c for pair in cards.values() for c in pair)])
    ledger,actions,refunds,allins = _route(hand,stacks,small,big)
    _check(sum(v for _,v in refunds)==chips(hand["refund"]),"未跟注退回不符")
    active = set(ledger.active)
    wagers = ledger.balances("blind","wager")
    for s,v in refunds:
        wagers[s] -= v
    pots = layer_pots(ledger.balances("ante"),wagers,active,merge=True)
    paid,diff = _payout(hand,pots,active,cards,big)
    extras = _extras(hand,active,big,allins,paid)
    after_poker = start.copy()
    for s in stacks:
        after_poker[s-1] += paid.get(s,0)-small-wagers[s]
    nets = _map(hand["nets"],active) if len(paid)>1 else {hand["winner"]:hand["net"]}
    _check(nets.keys()==paid.keys(),"净赢缺少对应座位")
    for s,v in nets.items():
        _check(type(v) is int and v==after_poker[s-1]-start[s-1],"逐座净赢不符")
    if len(paid)==1:
        s = hand["winner"]
        shown = hand["net"]-extras["insurance"].get(s,0)
        _check(type(hand.get("poker_net",0)) is int and type(hand.get("displayed_net",0)) is int and
               hand.get("poker_net",hand["net"])==hand["net"] and
               hand.get("displayed_net",shown)==shown,"实际净赢与横幅不符")
    for s in PLAYER_SEATS:
        expected = (after_poker[s-1]+extras["between_hands"].get(s,0)+extras["squid_credits"].get(s,0)
                    -extras["squid_debits"].get(s,0)-extras["insurance"].get(s,0))
        _check(expected==end[s-1],f"{s}号余额差额 {end[s-1]-expected}")
    return dict(actions=actions,refunds=refunds,gross_pots=[p.gross for p in pots],
                eligible=[list(p.eligible) for p in pots],payouts=paid,observed_difference=diff,
                balances_after_poker=after_poker,extras=extras,allins=allins)


def validate(hand, stacks_before, balances_after):
    """Validate review data against all nine start and next-boundary stacks."""
    try:
        return _validate(hand,stacks_before,balances_after)
    except (KeyError,TypeError,IndexError,AttributeError,OverflowError) as exc:
        raise ValueError(f"结算依据不完整 {exc}") from exc
