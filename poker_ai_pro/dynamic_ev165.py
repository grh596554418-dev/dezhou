"""Bind a dynamic participant ledger to the actual hand. No synthetic seats.

For the future only, keep the present lineup fixed. One away non-holder
therefore pays eventually. With two such absences the terminal transfer is
undefined and combined EV stays blocked. Player IDs never enter pot logic.
"""
from copy import deepcopy
from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

from .base73 import digest
from .hero60 import COVERED
from .round162 import Round, RULE_ID


def _binding(state, replay, packet):
    return digest([packet, state.hand_id, state.revision, state.evidence, state.squid_owners,
                   state.squid_remaining, state.seats, state.table_id, state.hero_cards,
                   state.visible_cards, state.pot, state.contributions, state.dealer,
                   replay.get("source_sha256"), replay.get("frame"), replay.get("hero_seat"),
                   replay.get("source_basis"), replay.get("data_class"),
                   replay.get("blinds"), replay.get("squid_counter_evidence"),
                   replay.get("legal_rule_profile"), replay.get("panel_route")])


def attach(state, replay, packet):
    """Called after betting ledger construction, before input fingerprinting."""
    replay["dynamic164"] = deepcopy(packet)
    replay["round_binding165"] = _binding(state, replay, packet)


def capture(state, tracker, replay, observation, dealt, *, exact_candidate=None):
    hook = getattr(tracker, "dynamic164", None)
    if not callable(hook):
        return
    try:
        packet = hook(state, tuple(sorted(dealt)), observation)
        recover = getattr(hook, "folded_decision217", None)
        if recover and not replay.get("binding_error") and "stacks" in replay:
            folded = {a["seat"] for a in replay["actions"] if a["kind"] == "fold"}
            packet = recover(state, dealt, observation, folded) or packet
        if packet["status"] == "legacy":
            return
        if (packet["status"] == "verified" and
                (observation is None or state.evidence != observation.frame_id or
                 observation.status != "ok" or packet["capture_ns"] != observation.capture_ns)):
            raise ValueError("Observation mismatch")
        if (exact_candidate and len(dealt)==9 and packet["status"]=="verified"
                and not getattr(hook, "_dynamic", False)
                and not packet.get("locks218") and not packet.get("hero_recovered")
                and not packet["round"]["away"] and all(x is True for x in state.seats)):
            from .squid86 import BADGES
            fields = replay.get("squid_counter_evidence",{}).get("badges218",{})
            if (len(fields)==9 and all(x in BADGES and fields[str(i)]["value"] == x
                    and .78 <= fields[str(i)]["confidence"] <= 1 and fields[str(i)]["reason"] in BADGES[x]
                    and (packet["seats"][str(i)] in packet["round"]["holders"]) == (x=="present")
                    for i,x in enumerate(state.squid_owners,1)) and exact_candidate()):
                return
    except (KeyError, ValueError, TypeError, AttributeError):
        packet = dict(status="blocked", detail="未取得与本帧一致的鱿鱼轮证据。")
    replay.pop("round_evidence86", None)
    attach(state, replay, packet)


@dataclass(frozen=True)
class Dynamic:
    round: Round
    dealt: frozenset
    holders: frozenset
    desktop: bool = False

    @property
    def big_blind(self):
        return self.round.bb

    @property
    def complete(self):
        return self.round.complete

    @property
    def payment_per_winner(self):
        return self.round.payment_per_winner

    @property
    def count(self):
        return len(self.round.players)

    @property
    def missing(self):
        return self.round.remaining + 1

    @property
    def forced(self):
        return bool(self.round.away - self.round.holders)

    def value(self, hero, award, speed=1.):
        if hero in self.holders or award == "hero" or self.forced:
            return float(self.payment_per_winner)
        # Last among m independent exponential times, the hero's speed
        # relative to peers is varied only in the sensitivity columns.
        m = self.missing - int(award == "other")
        risk = prod(i/(i+speed) for i in range(1, m))
        return self.payment_per_winner * (1 - self.count * risk)

    def bonus(self, winners, hero):
        sole = next(iter(winners)) if len(winners)==1 else None
        return self.value(hero, "none" if sole is None or sole in self.holders else
                          "hero" if sole == hero else "other")

    def facts(self):
        return dict(rule=RULE_ID, desktop=self.desktop, count=self.count, remaining=self.round.remaining,
                    dealt=sorted(self.dealt), holders=sorted(self.holders),
                    away=len(self.round.away), away_missing=len(self.round.away-self.round.holders),
                    ledger=digest(self.round.as_dict()))


def _locked218(state, replay, packet, r, slots):
    """Recheck the original missing fields and compare each recovered fact to the round."""
    record = packet.get("locks218")
    if record is None:
        return {}, None
    cross = record["cross_hand"]
    names = record["owners"]
    left = record["remaining"]
    anchor = record["source_remaining"]
    counter = replay["squid_counter_evidence"]
    if cross:
        source_prefix, _, source_number = record["source_hand"].rpartition(":")
        current_prefix, _, current_number = state.hand_id.rpartition(":")
        if (not source_prefix or source_prefix != current_prefix or not source_number.isdecimal()
                or not current_number.isdecimal() or int(source_number)+1 != int(current_number)):
            raise ValueError("Non-adjacent source")
    if (not isinstance(names,dict) or not (names or left is not None)
            or not names.keys() <= slots.keys()
            or type(cross) is not bool or type(record["serial"]) is not int or record["serial"] < 0
            or type(anchor) is not int or anchor < 1
            or type(record["source_ns"]) is not int or not 0 <= record["source_ns"] < packet["capture_ns"]
            or not record["source_frame"] or record["source_frame"] == state.evidence
            or not record["source_hand"] or (record["source_hand"] != state.hand_id) != cross
            or cross and (anchor < 2 or left is not None or anchor-r.remaining not in (0,1))
            or not cross and anchor != r.remaining):
        raise ValueError("Unbound lock source")
    if left is not None:
        raw = counter["raw"]
        if (type(left) is not int or left != r.remaining or state.squid_remaining not in (None,left)
                or raw["value"] not in (None,left) or "conflict" in (raw.get("reason") or "")):
            raise ValueError("Conflicting locked counter")
    for key, value in names.items():
        raw = counter["badges218"][key]
        if (value != ("present" if slots[key] in r.holders else "absent")
                or cross and value != "present"
                or state.squid_owners[int(key)-1] not in (None,value)
                or raw["value"] not in (None,value) or "conflict" in (raw.get("reason") or "")):
            raise ValueError("Conflicting locked badge")
    return names,left


def resolve(state, replay, dealt, bb):
    def blocked(message):
        return None, dict(status="blocked", reason="dynamic_unconfirmed", detail=message)
    try:
        packet = replay["dynamic164"]
        if not isinstance(packet, dict) or packet.get("status") != "verified":
            return blocked(str(packet.get("detail") or "动态参轮资格待确认。"))
        r = Round.from_dict(packet["round"])
        slots = packet["seats"]
        placed = frozenset(dealt)
        owners = state.squid_owners
        locked, left = _locked218(state, replay, packet, r, slots)
        folded = set(packet.get("folded217", ()))
        if folded and (not folded < placed or replay["hero_seat"] in folded or
                       folded != {a["seat"] for a in replay["panel_route"] if a["kind"] == "fold"} or
                       folded != {a["seat"] for a in replay["actions"] if a["kind"] == "fold"}):
            return blocked("弃牌与参轮记录不一致。")
        if (replay["game"] != "classic-squid" or replay.get("binding_error")
                or replay.get("squid_proof101") or replay.get("round_evidence86")
                or _binding(state, replay, packet) != replay["round_binding165"]
                or packet["frame_id"] != state.evidence or not state.evidence
                or packet["hand_id"] != state.hand_id or state.hand_id != replay["hand_id"]
                or packet["revision"] != state.revision or state.revision != replay["state_version"]
                or type(packet["capture_ns"]) is not int or packet["capture_ns"] < 0
                or r.complete or r.bb != bb or bb != replay["blinds"][1]
                or (left is None and (type(state.squid_remaining) is not int or state.squid_remaining != r.remaining))
                or not isinstance(slots, dict) or set(slots) != set(map(str, placed))
                or frozenset(slots.values()) != r.seated or len(slots) != len(r.seated)
                or len(placed) != len(dealt) or not 2 <= len(placed) <= 9
                or not all(type(s) is int and 1<=s<=9 and (s in folded or state.seats[s-1] is True) for s in placed)
                or replay["hero_seat"] not in placed or len(owners)!=9):
            return blocked("参轮快照与发牌、来源或剩余数不符。")
        if r.blocked:
            return blocked("两名或以上无鱼玩家离座，轮末付款人未定，暂停综合 EV。")
        held = frozenset(s for s in placed if slots[str(s)] in r.holders)
        counter = replay.get("squid_counter_evidence", {})
        if counter and (counter.get("frame") != replay["frame"]
                        or counter.get("accepted") != state.squid_remaining
                        or left is None and counter.get("raw",{}).get("value") != r.remaining):
            return blocked("动态轮与本帧剩余数不一致。")
        badge = counter.get("hero_badge", {})
        away = packet.get("away245", {})
        if away:
            from .squid86 import BADGES
            if (not isinstance(away,dict) or len(set(away.values()))!=len(away)
                    or not set(away.values()) <= r.away & r.holders
                    or set(away)!={str(i) for i,v in enumerate(owners,1) if i not in placed and v=="present"}):
                return blocked("未发牌持鱼者与原参轮记录冲突。")
            for key in away:
                raw = counter["badges218"][key]
                if (raw["value"]!="present" or raw["reason"] not in BADGES["present"]
                        or not .78<=raw["confidence"]<=1 or state.contributions[int(key)-1]!=0):
                    return blocked("未发牌持鱼者证据未核实。")
        for seat, value in enumerate(owners, 1):
            if seat in folded or str(seat) in locked:
                continue
            if seat not in placed:
                if value not in (None, "absent") and str(seat) not in away:
                    return blocked("未发牌座位存在未核对持鱼标志。")
                continue
            if (seat == replay["hero_seat"] == 1 and value is None
                    and packet.get("hero_recovered") is True and badge.get("reason") == COVERED
                    and badge.get("value") is None and counter.get("accepted") == r.remaining):
                continue
            if value != ("present" if seat in held else "absent"):
                return blocked("本轮持鱼账本与当前鱼标未核对。")
        desktop = (replay.get("data_class")=="VERIFIED" and
                   (replay.get("source_basis")=="capture_frame_sha256" or
                    str(state.evidence).startswith("desktop:")))
        current = Dynamic(r, placed, held, desktop)
        detail = f"本轮累计 {current.count} 人，离座 {len(r.away)} 人，{r.total} 条鱼，按当前人员不再变动估算。"
        if current.forced:
            detail += "若离座无鱼玩家不再返回，将由其付款。"
        return current, dict(status="verified", reason="dynamic165", detail=detail, **current.facts())
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        return blocked("动态鱿鱼证据不完整或冲突。")


def facts(snapshot):
    state, replay = snapshot["state"], snapshot["replay"]
    current, part = resolve(SimpleNamespace(**state), replay,
                            replay["legal_rule_profile"]["clockwise_dealt_seats"], replay["blinds"][1])
    if not current:
        raise ValueError(part["detail"])
    return current.facts()


def project(state, hero, own, peers, none, speeds):
    transfers = [own * state.value(hero, "hero", speed) + peers * state.value(hero, "other", speed)
                 + none * state.value(hero, "none", speed) for speed in speeds]
    risks = [(1-value/state.payment_per_winner)/state.count for value in transfers]
    return risks, transfers, dict(dynamic165=state.facts())
