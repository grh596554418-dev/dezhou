"""Bounded new reads of all-in actions and runouts before the first receipt.

The two encodes at one capture time are a cross-check, not two observations.
Never choose a winner here. The independent receipt/balance review must select
one complete ledger, including any refund, insurance and later transfers.
"""
from bisect import bisect_left
from contextlib import closing

import cv2
import numpy as np

from .. import h5_831 as h5
from ..calibration import REFERENCE_SIZE
from . import continuous176, review182, route262


def _require(valid, message):
    if not valid:
        raise ValueError("全下复核：" + message)


def _lower_loop(image, index):
    """Narrow compact-board fallback for 6 vs 8. Require both glyph masks,
    two template families and one lower counter across both thresholds.
    """
    x = h5.BOARD_X[index]
    roi = image[405:479, x-2:x+48]
    mask = (np.min(roi, axis=2) > 180).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    cards = [roi[y:y+h, left:left+w] for left, y, w, h, area in stats[1:]
             if 38 <= w <= 49 and 57 <= h <= 71 and area >= 1200]
    if len(cards) != 1:
        return
    card = cards[0]
    suit = h5.board_suit239(card)
    if not suit:
        return
    for rank, limit in ((h5.card_rank_patch(card), .06), (h5._ink_rank246(card, suit), .14)):
        if rank is None:
            return
        scores = h5.rank_distances(rank, "hero")
        board = {}
        for label, template in h5.board_rank_templates():
            distance = float(np.abs(rank-template).mean())/255
            board[label] = min(board.get(label, 1), distance)
        for match, threshold in ((scores, limit), (sorted((d, k) for k, d in board.items()), .14)):
            if (len(match) < 2 or match[0][1] != "6" or match[0][0] > threshold or
                    match[1][0]-match[0][0] < .05):
                return
        for threshold in (100, 160):
            contours, tree = cv2.findContours((rank >= threshold).astype(np.uint8),
                                               cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) != 2 or tree[0, 1, 3] != 0 or cv2.contourArea(contours[1]) < 25:
                return
            left, y, w, h = cv2.boundingRect(contours[1])
            if not (9 <= y <= 13 and 18 <= y+h <= 23 and 6 <= left+w/2 <= 10):
                return
    return "6" + suit


def _read(path, indexes, stamps, dealer):
    result = {}
    with closing(review182._decode(path, sorted(indexes), stamps, 1)) as stream:
        for i, frame, obs, _ in stream:
            r = review182._evidence(i, obs)
            _require(r["status"] == "ok" and not r["room_change"] and not r["boundary"]
                     and r["dealer"] == dealer and not r["banner"] and not r["transfers"],
                     f"第{i}帧 桌况、结算边界或转账不明确")
            board = r["board"]
            fallback = []
            if None in board and r["layout"] == "compact":
                image = cv2.resize(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR),
                                   REFERENCE_SIZE, interpolation=cv2.INTER_AREA)
                for pos, card in enumerate(board):
                    if card is None:
                        field = obs.fields.get(f"board.{pos+1}")
                        if field and any(k in field.reason for k in ("conflict", "duplicate", "occluded")):
                            continue
                        board[pos] = _lower_loop(image, pos)
                        if board[pos]:
                            fallback.append(pos+1)
            squid = obs.fields.get("squid.remaining")
            remaining = (squid.value if squid and squid.confidence >= .85 and
                         squid.reason == "squid_icon_contrast_digit" else None)
            result[i] = dict(frame=i, board=board, pot=r["pot"], stack_candidates=r["stack_candidates"],
                             action_labels=list(r["action_labels"] or []), remaining=remaining,
                             contributions=r["contributions"], lower_loop=fallback)
    _require(set(result) == set(indexes), "复读帧数不完整")
    return result


def _allin(rows, actions):
    """A new postflop wager must be the sole debit on a previously empty street."""
    known = [e for e in actions if e["basis"] == "sole_allin_debit262"]
    if not known:
        for before, after in zip(rows, rows[1:]):
            street = after["street"]
            paid = after.get("contributions")
            if (street == "preflop" or street != before["street"] or not paid or
                    before.get("contributions") != [0]*9 or sum(bool(n) for n in paid) != 1
                    or not before.get("stack_candidates") or not before.get("pot")):
                continue
            pos = next(i for i, n in enumerate(paid) if n)
            n = paid[pos]
            if (not route262.amount(n) or before["stack_candidates"][pos] != n or
                    before["pot"]+n != after.get("pot") or
                    any(e["street"] == street and e["seat"] == pos+1 and
                        e["kind"] in ("bet","raise") for e in actions)):
                continue
            known.append(dict(frame=after["frame"], money_frame=after["frame"],
                              prior_money_frame=before["frame"], amount=n, seat=pos+1,
                              street=street, kind="bet", basis="sole_allin_debit262"))
        actions.extend(known)
        actions.sort(key=lambda e: e["frame"])
    _require(len(known) == 1, "未识别唯一全下扣款")
    event = known[0]
    index = {r["frame"]:r for r in rows}
    pos = event["seat"]-1
    prior = index[event["prior_money_frame"]]
    after = index[event["money_frame"]]
    delta = event["amount"]
    _require(prior.get("stack_candidates") and prior["stack_candidates"][pos] == delta and
             prior.get("pot") and prior["pot"]+delta == after.get("pot") and
             prior.get("contributions") and after.get("contributions") and
             [n+(delta if j == pos else 0) for j,n in enumerate(prior["contributions"])]
             == after["contributions"], "短跟与单席底池增量不符")
    zero = [r["frame"] for r in rows if r["frame"] >= after["frame"] and
            r.get("stack_candidates") and r["stack_candidates"][pos] == 0 and
            r.get("pot") == after["pot"] and r.get("contributions") == after["contributions"]]
    _require(len(set(zero)) >= 2, "全下清零证据不足")
    event["zero_frames"] = zero[:2]
    return event


def _street(r):
    board = r["board"]
    cards = [x for x in board if x]
    if len(cards) in (0,3,4,5) and board == cards+[False]*(5-len(cards)):
        return {0:"preflop", 3:"flop", 4:"turn", 5:"river"}[len(cards)]


def _tail(samples, actions, dealt):
    """Recover later streets only after a closed preflop with two funded seats."""
    first = samples[0]
    live = set(dealt)-{e["seat"] for e in actions if e["kind"] == "fold"}
    funded = sorted(s for s in live if first["stack_candidates"][s-1])
    _require(len(funded) == 2 and len(live) == 3 and _street(first) == "preflop"
             and all(e["street"] == "preflop" for e in actions), "缺口起点不是可复核的翻前闭合")
    events = []
    last = {s:None for s in funded}
    rows = []
    prefix = []
    for i, r in enumerate(samples):
        street = _street(r)
        if street:
            cards = [v for v in r["board"] if v]
            _require(cards[:len(prefix)] == prefix and len(set(cards)) == len(cards),
                     "公牌逆序或冲突")
            prefix = cards
            rows.append(dict(r, street=street, board=cards, pot_display_candidate=r["pot"]))
        _require(len(r["action_labels"]) == 9, "行动字幕缺失")
        for s in funded:
            kind = r["action_labels"][s-1]
            if not kind or kind == last[s]:
                continue
            _require(street in ("flop","turn","river") and kind in ("check","bet","call","fold")
                     and (not events or events[-1][0] != i), "字幕次序或所在街未证实")
            events.append((i, s, kind, street))
            last[s] = kind
    _require(len(prefix) == 5 and events and events[-1][2] == "fold", "未见完整发牌与边池闭合")
    pot = first["pot"]
    balances = {s:first["stack_candidates"][s-1] for s in live}
    _require(all(route262.amount(n) for n in balances.values()), "未证实翻前余额")
    def money(r):
        return r["pot"], {s:r["stack_candidates"][s-1] for s in live}
    _require(all(money(r) == (pot, balances) for r in samples[:events[0][0]]),
             "首个字幕前存在未解释收支")
    for j, (i, seat, kind, street) in enumerate(events):
        end = events[j+1][0] if j+1 < len(events) else len(samples)
        window = samples[i:end]
        changes = [r for r in window if money(r) != (pot, balances)]
        debit = kind in ("bet","call")
        _require(bool(changes) == debit, "字幕与余额变动不一致")
        after = changes if debit else window
        _require(len(after) >= 2 and after == window[-len(after):] and
                 all(money(r) == money(after[0]) for r in after), "扣款未稳定或跨越其他行动")
        total, stacks = money(after[0])
        _require(route262.amount(total) and all(route262.amount(v) for v in stacks.values()),
                 "收支缺失")
        delta = total-pot
        _require((delta > 0 if debit else delta == 0) and
                 all(balances[s]-stacks[s] == (delta if s == seat else 0) for s in live),
                 "单席收支无法解释底池")
        actions.append(dict(frame=samples[i]["frame"], street=street, seat=seat, kind=kind,
                            amount=delta, basis="caption_stack_pot266", money_frame=after[0]["frame"],
                            stack_frames=[r["frame"] for r in after[:2]]))
        pot, balances = total, stacks
    return rows

def resolve(video, state, group, parts, times, clocks, auxiliary, landmarks, info, stop):
    dealer = group["parts"][0]["dealer"]
    rows = [r for p in parts for r in p["raw"]["observations"]]
    route = route262.rebuild(rows, dealer, info)
    actions = route["actions"]
    _require(rows and not route["unordered_frames"], "原行动序列不完整")
    event = _allin(rows, actions)
    pos = event["seat"]-1
    start = rows[-1]["frame"]
    end = group["end"]
    _require(group["start"] <= start < end < stop <= len(times), "帧边界不连续")
    anchors = {event["prior_money_frame"], event["money_frame"], *event["zero_frames"]}
    missing = not rows[-1]["board"] and rows[-1]["street"] == "preflop"
    if missing:
        _require(end-start <= 96 and times[end]-times[start] <= 45_000_000_000 and
                 all(0 < times[i+1]-times[i] <= 1_500_000_000 for i in range(start, end-1)),
                 "尾段过长或断源")
        tail = list(range(start, end))
    else:
        _require(len(rows[-1]["board"]) == 5 and start+1 < end, "河牌未证实")
        tail = [start, start+1]
    _require(min(anchors) >= group["start"] and max(anchors) <= start, "全下证据越界")
    main = _read(video, anchors.union(tail), times, dealer)
    expected = {r["frame"]:r for r in rows}
    for i in anchors:
        before = expected[i]
        actual = main[i]
        _require(actual["pot"] == before["pot"] and
                 actual["contributions"] == before["contributions"] and
                 actual["stack_candidates"][pos] == before["stack_candidates"][pos],
                 f"主片第{i}帧全下筹码与索引不符")
    samples = [main[i] for i in tail]
    last = samples[-1]
    _require(_street(last) == "river" and samples[-2]["board"] == last["board"]
             and samples[-2]["pot"] == last["pot"] and len(set(last["board"])) == 5
             and all(last["board"][:len(r["board"])] == r["board"] for r in rows),
             "五张公共牌或底池未得到多帧确认")
    anchors.update([start, *tail[-2:]])
    if missing:
        _require(samples[0]["pot"] == rows[-1]["pot"] and
                 samples[0]["stack_candidates"] == rows[-1]["stack_candidates"],
                 "尾段起点与原索引不符")
        recovered = _tail(samples, actions, info["dealt"])
        rows = rows[:-1] + recovered
        for e in actions:
            if e["basis"] == "caption_stack_pot266":
                anchors.update([e["frame"], *e["stack_frames"]])
    hands = route262.derive(rows, dealer, route, info)
    _require(hands and all(h.get("gross_pots") and h["pot"] + h["refund"] == last["pot"]
                           for h in hands), "总底池与分池及退回不符")
    stamps, _ = clocks
    mapping = {i:bisect_left(stamps, times[i]) for i in sorted(anchors)}
    _require(all(j < len(stamps) and stamps[j] == times[i] for i,j in mapping.items()) and
             len(set(mapping.values())) == len(mapping), "连续片采集时钟无法一一对齐")
    counterpart = _read(video.with_name(continuous176.MOVIE), mapping.values(), stamps, dealer)
    proof = []
    for i,j in mapping.items():
        a, b = main[i], counterpart[j]
        _require(all(a[k] == b[k] for k in ("pot","board","action_labels","stack_candidates",
                                              "contributions","remaining")),
                 f"主片第{i}帧与连续片第{j}帧冲突")
        proof.append(dict(a, continuous=j, capture_ns=times[i]))
    squid = [r for r in proof if isinstance(r["remaining"],int) and 1 <= r["remaining"] <= 9]
    classic = len(squid) >= 2 and len({r["remaining"] for r in squid}) == 1
    evidence = dict(frames=proof, classic_squid=classic, prepayment=last["stack_candidates"])
    return dict(route=route, hands=hands, evidence=evidence)
