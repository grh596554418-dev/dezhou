"""Cross-hand, player-keyed ledger. One ledger per verified table session.

observe accepts *complete, directly checked* hand snapshots, not individual OCR
events or a list of players dealt cards. The caller confirms table continuity,
round boundaries and qualification. Newcomers awaiting their first hand must
be excluded. Away identities survive a seat change or reuse.
"""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .round162 import MAX_SEATS, Round, _players, player_id


def _canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _check_seats(seats):
    if not isinstance(seats, dict) or any(type(s) is not int or not 1 <= s <= MAX_SEATS for s in seats):
        raise ValueError("座位必须为 1 至 9 的整数。")
    return _players(seats.values())


def _transition(old, seated, held, remaining):
    if not old or old.complete:
        raise ValueError("需要确认新一轮。")
    if old.holders & seated != old.holders & held:
        raise ValueError("持鱼标志丢失，请核对离座与换座。")
    # A departure or a return alone may trigger the last-fish forfeiture.
    # In particular, one of two absent nonholders can return and receive it.
    if old.remaining == 1 and remaining == 0:
        boundary = old.lineup(seated)
        if boundary.complete:
            return boundary
    gained = held - old.holders
    if not gained <= old.seated:
        raise ValueError("新人或归座者不能补领此前不在座时的鱿鱼。")
    # Last-fish forfeiture can issue a second, automatic fish immediately.
    # Both possible main-pot winners must imply the same final settlement.
    if len(gained) > 1:
        if (len(gained) != 2 or remaining != 0 or old.remaining != 2 or
                len(old.away - old.holders) != 1 or old.seated != seated):
            raise ValueError("连续手牌之间新增多条鱿鱼，需补证。")
        state = old.after_hand([min(gained)])
    else:
        state = old.after_hand(gained) if gained else old
    if state.complete:
        if state.seated != seated:
            raise ValueError("旧轮结算与新阵容交叠，请核对轮次。")
    else:
        state = state.lineup(seated)
    return state


class Ledger:
    def __init__(self, bb=6):
        if type(bb) is not int or bb <= 0:
            raise ValueError("大盲必须为正整数。")
        self.bb = bb
        self.current = None
        self.hand_id = None
        self.serial = 0
        self._seats = {}
        self._seen = set()
        self._events = []

    @property
    def seats(self):
        return self._seats.copy()

    @property
    def events(self):
        return deepcopy(self._events)

    def _check(self, hand_id, seats, new_round):
        player_id(hand_id)
        if type(new_round) is not bool:
            raise ValueError("须明确是否另开一轮。")
        if hand_id in self._seen and hand_id != self.hand_id:
            raise ValueError("旧手牌记录不可覆盖当前账本。")
        return _check_seats(seats)

    def _record(self, kind, hand_id, seats, state, new_round, reason=""):
        self.serial += int(self.current is None or new_round)
        self.current, self.hand_id, self._seats = state, hand_id, dict(seats)
        self._seen.add(hand_id)
        self._events.append(dict(kind=kind, serial=self.serial, hand_id=hand_id,
                                 seats=self._seats, state=state.as_dict(),
                                 reason=reason, new_round=new_round))
        return state

    def observe(self, hand_id, seats, holders, remaining, *, new_round=False):
        """Atomic, idempotent. holders is the complete set of *seated* holder IDs."""
        seated = self._check(hand_id, seats, new_round)
        held = _players(holders)
        if type(remaining) is not int or remaining < 0 or not held <= seated:
            raise ValueError("待核对的在座鱼标或余数。")
        old = self.current
        if hand_id == self.hand_id:
            if (seats != self._seats or held != old.holders & seated or remaining != old.remaining or
                    new_round and not self._events[-1]["new_round"]):
                raise ValueError("同一手牌内的阵容或鱼数冲突。")
            return old
        if old is None or new_round:
            if new_round and held:
                raise ValueError("新轮首手不应已持鱼。")
            if old is not None and not old.complete:
                # A missing closing frame is not a license to fabricate a payer.
                if old.blocked or not (old.remaining == 1 or
                        old.remaining == 2 and len(old.away - old.holders) == 1):
                    raise ValueError("旧轮尚未核实结束，请检查跨轮证据。")
            state = Round(seated, held, bb=self.bb)
            if state.complete:
                raise ValueError("不能从结算画面新建本轮。")
            kind = "start" if old is None else "next"
        else:
            state = _transition(old, seated, held, remaining)
            kind = "hand"
        if state.remaining != remaining or state.holders & seated != held:
            raise ValueError("累计参轮人数、在座及离座鱼标与余数不一致。")
        return self._record(kind, hand_id, seats, state, new_round)

    def restart(self, hand_id, seats, proof):
        """Begin an independent nine-player segment. Never close the old ledger."""
        seated = self._check(hand_id, seats, True)
        old = self.current
        if (not old or old.complete or old.blocked or hand_id == self.hand_id
                or len(seated) != MAX_SEATS or type(proof) is not dict
                or set(proof) != {"frames", "stamps", "button", "next_button",
                                 "holders", "before", "paid", "opening", "prior_hand"}):
            raise ValueError("新账段缺少完整的旧轮及九座证据")
        if proof["prior_hand"] != self.hand_id:
            raise ValueError("断档证据与账本不符")
        frames, stamps = proof["frames"], proof["stamps"]
        if (type(frames) is not list or len(frames) != 5
                or len({player_id(f) for f in frames}) != 5
                or type(stamps) is not list or len(stamps) != 5
                or any(type(n) is not int or n < 0 for n in stamps)
                or any(b <= a for a, b in zip(stamps, stamps[1:]))
                or stamps[-1] - stamps[0] > 30_000_000_000
                or max(stamps[1]-stamps[0], stamps[-1]-stamps[-2]) >= 2_000_000_000):
            raise ValueError("缺少两组独立、及时的画面")
        button, next_button = proof["button"], proof["next_button"]
        held, before, paid, opening = (proof[k] for k in ("holders", "before", "paid", "opening"))
        if (type(button) is not int or button not in seats or type(next_button) is not int
                or next_button != (button-1 or MAX_SEATS)
                or type(held) is not list or any(type(s) is not int or s not in seats for s in held)
                or len(held) != 7 or len(set(held)) != 7
                or any(type(row) is not list or len(row) != MAX_SEATS
                       or any(type(n) is not int or n < 0 for n in row)
                       for row in (before, paid, opening))
                or any(paid[s-1] - before[s-1] != old.payment_per_winner for s in held)
                or opening != paid):
            raise ValueError("旧轮鱼标、结算变化或新轮开局筹码不一致")
        state = Round(seated, bb=self.bb)
        self._record("restart", hand_id, seats, state, True, "前段断档未结，按结算与开轮直读重新建账")
        self._events[-1]["proof"] = deepcopy(proof)
        return state

    def correct(self, hand_id, seats, round_state, reason, *, new_round=False):
        """Full, explicit replacement with a permanent reason in the event log."""
        seated = self._check(hand_id, seats, new_round)
        player_id(reason)
        if (not isinstance(round_state, Round) or round_state.bb != self.bb or
                round_state.seated != seated or new_round and self.hand_id == hand_id):
            raise ValueError("补录阵容、盲注或轮次不匹配。")
        return self._record("correct", hand_id, seats, round_state, new_round, reason)

    def as_dict(self):
        events = self.events
        for entry in events:
            entry["seats"] = [[s,p] for s,p in sorted(entry["seats"].items())]
        return dict(schema=163, bb=self.bb, events=events)

    @classmethod
    def from_dict(cls, data):
        if (not isinstance(data, dict) or set(data) != {"schema", "bb", "events"} or
                data["schema"] != 163 or type(data["events"]) is not list):
            raise ValueError("账本格式错误。")
        ledger = cls(data["bb"])
        try:
            for event in data["events"]:
                state = Round.from_dict(event["state"])
                seats = dict(event["seats"])
                args = event["hand_id"], seats
                if event["kind"] == "restart":
                    ledger.restart(*args, event["proof"])
                elif event["kind"] == "correct":
                    ledger.correct(*args, state, event["reason"], new_round=event["new_round"])
                else:
                    ledger.observe(*args, state.seated & state.holders, state.remaining,
                                   new_round=event["new_round"])
            if _canonical(data) != _canonical(ledger.as_dict()):
                raise ValueError("账本事件复核不一致。")
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("账本记录损坏。") from exc
        return ledger

    def save(self, path, scope):
        """Replace one session checkpoint atomically. scope binds it to the caller's table/session."""
        body = dict(scope=player_id(scope), ledger=self.as_dict())
        raw = _canonical(dict(body=body, sha256=sha256(_canonical(body)).hexdigest()))
        path = Path(path)
        temp = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temp = Path(f.name)
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, scope):
        packet = json.loads(Path(path).read_bytes())
        body = packet.get("body") if type(packet) is dict else None
        if (not isinstance(body, dict) or body.get("scope") != player_id(scope) or
                packet.get("sha256") != sha256(_canonical(body)).hexdigest()):
            raise ValueError("账本来源或完整性核对失败。")
        return cls.from_dict(body.get("ledger"))
