"""Always-visible table readings and the seat identity editor."""

from dataclasses import asdict
import sqlite3
import tkinter as tk
from tkinter import messagebox, ttk

from ..seat_rules import CLOCKWISE_SEATS, PREFLOP_POSITIONS, blind_seats, positions_by_seat
from ..observation import Field
from .decision_inputs import select_inputs
from .display187 import DisplayHistory, FIELDS, POT, COUNTER, LEGEND, MAX_AGE


def table_readings(observation, state, identities=(), references=(), inputs=None):
    selected = inputs or select_inputs(observation, state, identities)
    identities = selected.identities if selected.identities else identities

    def reading(field):
        item = selected.fields[field]
        if (field.startswith("squid.seat.") and item.status == "unknown"
                and state.status == "ok" and state.evidence == selected.frame == observation.frame_id
                and state.squid_owners and state.squid_remaining):
            accepted = state.squid_owners[int(field.rsplit(".", 1)[1])-1]
            if accepted in ("present", "absent"):
                return {**asdict(item), "frame": selected.frame, "source": "squid86",
                        "status": "known", "value": accepted}
        return {**asdict(item), "frame": selected.frame}

    table = {key: reading(key) for key in
             ("table_id", "dealer", *(f"hero.{i}" for i in (1, 2)), "hero.call_cost",
              *(f"board.{i}" for i in range(1, 6)), "pot.total", "pot.collected", "squid.remaining")}
    seats = []
    for seat in range(1, 10):
        prefix = f"seat.{seat}."
        field = prefix+"bet"
        wager = reading(field)
        wager["candidate"] = asdict(observation.fields.get(prefix+"bet_candidate", Field()))
        archived = next((entry for entry in state.absent_contributions if entry.seat == seat), None)
        if archived:
            wager["prior_contribution"] = asdict(archived)
        name = reading(prefix+"name")
        name["candidates"] = observation.fields.get(prefix+"name_candidates", Field()).value
        if name["value"] is None and (name["raw"]["reason"] == "duplicate_nickname_match"
                                      or name["candidates"] and len(name["candidates"]) > 1):
            name["status"] = "conflict"
        seats.append({"seat": seat, "identity": identities[seat-1] if identities else None,
                      "name": name, "bet": wager, "stack": reading(prefix+"stack"),
                      "squid": reading(f"squid.seat.{seat}"),
                      "reference": next((row for row in references if row["seat"] == seat), None)})
    return {"frame": observation.frame_id, "table": table, "seats": seats,
            "capture_ns": observation.capture_ns, "valid_until_ns": state.valid_until_ns,
            "status": observation.status, "state_status": state.status,
            "money_conflict": state.money_conflict,
            "current": state.evidence in (None, observation.frame_id) and selected.frame == observation.frame_id,
            "boundary": (observation.source_id, state.table_id, state.hand_id, state.street),
            "surface": observation.fields.get("surface", Field()).value, "occupied": state.seats,
            "not_dealt": tuple(seat for seat in range(1,10)
                               if observation.fields.get(f"seat.{seat}.not_dealt",Field()).value is True)}


def ledger_badge(payload, record):
    """Decorate only this frame's seat view. Keep the raw read and state untouched."""
    if not isinstance(record,dict) or record.get("ledger_status")!="READY":
        return payload
    from types import SimpleNamespace
    from ..squid_proof101 import validate
    try:
        snap = record["input_snapshot"]
        replay = snap["replay"]
        proof = replay.get("squid_proof101")
        if not proof:
            return payload
        state = SimpleNamespace(**snap["state"])
        dealt = replay["legal_rule_profile"]["clockwise_dealt_seats"]
        info = validate(state,replay,dealt)
        view = payload["table_readings"]
        seats = view["seats"]
        row = seats[0]
        item = row["squid"]
        if (not info or not view["current"] or view["state_status"]!="ok"
                or view["status"]!="ok" or view["frame"]!=state.evidence
                or view["capture_ns"]!=proof["capture_ns"] or view["boundary"][0]!=proof["source_id"]
                or tuple(view["boundary"][2:])!=(state.hand_id,state.street)
                or row["seat"]!=1 or item["status"]!="unknown" or item["value"] is not None
                or [r["squid"]["value"] for r in seats]!=info["raw_owners"]
                or view["table"]["squid.remaining"]["value"]!=info["counter"]
                or any(payload["evidence"].get(k)!=raw for k,raw in proof["fields"].items())):
            return payload
    except (AttributeError, TypeError, ValueError, IndexError, KeyError):
        return payload
    label = "有" if info["value"]=="present" else "无"
    detail = (f"1号位鱼标被按钮遮挡，账本确认九人发牌。同帧其余八席共 "
              f"{info['raw_owners'].count('present')} 席持鱼，剩余 {info['counter']} 条，补证为{label}。")
    entry = dict(item,source="squid101",status="known",value=info["value"],basis=detail)
    return dict(payload,table_readings=dict(view,seats=[dict(row,squid=entry),*seats[1:]]),
                ledger=dict(payload["ledger"],squid_proof101=dict(info,detail=detail)))


def display_locks219(readings, state):
    """Annotate only the current card/position captions, never the observation or the ledger."""
    locked = getattr(state, "locked219", None)
    if (not isinstance(locked,tuple) or not readings or not readings.get("current")
            or readings.get("surface") != "table" or readings.get("status") != "ok"
            or state.status not in ("ok","amount_unconfirmed") or not state.hand_id
            or readings.get("frame") != state.evidence
            or tuple(readings["boundary"][1:]) != (state.table_id,state.hand_id,state.street)):
        return readings
    sources = dict(state.sources219)
    notes = {}
    for key in locked:
        item = readings["table"].get(key)
        if (not item or item.get("status") == "conflict" or not sources.get(key)
                or sources[key] == state.evidence):
            continue
        if key == "dealer":
            value = state.dealer
        else:
            prefix, _, number = key.partition(".")
            cards = {"hero":state.hero_cards,"board":state.visible_cards}.get(prefix)
            if not cards or not number.isdecimal() or not 1 <= int(number) <= len(cards):
                continue
            value = cards[int(number)-1]
        if value is not None and item.get("value") in (None,value):
            notes[key] = value
    return dict(readings, annotations219=notes)


def display_locks218(readings, dynamic, decision=None):
    """Add render-only captions, never monetary/identity evidence or accepted values."""
    packet = getattr(dynamic, "latest", None)
    if (isinstance(packet,dict) and isinstance(decision,dict) and decision.get("folded217")
            and decision.get("frame_id") == packet.get("frame_id") == readings.get("frame")
            and decision.get("revision") == packet.get("revision")):
        packet = decision
    if not readings or not isinstance(packet, dict) or packet.get("status") != "verified":
        return readings
    locks = packet.get("locks218")
    if not locks:
        return readings
    ledger = dynamic.ledger
    current = ledger.current
    if (not current or current.complete or current.blocked or locks["serial"] != ledger.serial
            or readings.get("surface") != "table" or not readings.get("current")
            or readings.get("state_status") != "ok" or readings.get("status") != "ok"
            or readings["boundary"][2] != packet["hand_id"] or ledger.hand_id != packet["hand_id"]
            or readings["frame"] != packet["frame_id"] or readings["capture_ns"] != packet["capture_ns"]
            or locks["source_ns"] >= packet["capture_ns"]):
        return readings
    captions = {}
    left = locks.get("remaining")
    if left is not None:
        item = readings["table"]["squid.remaining"]
        if type(left) is not int or left != current.remaining or item["status"]=="conflict":
            return readings
        if item["value"] is None:
            captions[COUNTER] = f"剩余鱿鱼 {left}（沿）"
    seats = ledger.seats
    for key, value in locks["owners"].items():
        seat = int(key)
        if (seat not in seats or not 1 <= seat <= 9
                or value != ("present" if seats[seat] in current.holders else "absent")):
            return readings
        item = readings["seats"][seat-1]["squid"]
        if item["status"] == "conflict":
            return readings
        if item["value"] is None:
            captions[seat,"squid"] = "有（沿）" if value == "present" else "无（沿）"
    return dict(readings, captions218=captions) if captions else readings


def shown(item):
    if item["status"] == "conflict":
        return "冲突"
    value = item["value"]
    if value is None:
        return "待确认"
    if value is False and item["status"] != "provisional":
        return "—"
    display = "—" if value is False else {"present": "有", "absent": "无"}.get(value, str(value))
    if item.get("source") in ("squid86","squid101"):
        return f"{display}（补）"
    if item.get("source") in ("digits189", "pot191"):
        return f"{display}?"
    if item.get("source") == "pixels195":
        return f"{display}（核）" if value else "0"
    if item.get("held"):
        return f"{display}（上帧）"
    return f"{display}（可疑）" if item["status"] == "provisional" else display


def field_label(key):
    labels = {"table_id": "桌号", "dealer": "庄位", "pot.total": "总底池", "pot.collected": "已归池筹码",
              "hero.to_act": "本方行动", "hero.call_cost": "跟注按钮金额",
              "offline_scenario": "本帧动作账本与权益情景",
              "call_cost": "跟注金额", "squid.remaining": "剩余鱿鱼", "squid.rule_context": "鱿鱼结算条件"}
    if key in labels:
        return labels[key]
    parts = key.split(".")
    if len(parts) == 3 and parts[0] == "seat":
        kind = {"bet": "下注", "stack": "后手"}.get(parts[2], parts[2])
        return f"{parts[1]}号位{kind}"
    if key.startswith("squid.seat."):
        return f"{parts[-1]}号位鱿鱼"
    if parts[0] in ("hero", "board"):
        return f"{'底牌' if parts[0] == 'hero' else '公共牌'}{parts[-1]}"
    return key


def advice_notes(analysis):
    return tuple(f"{label} · " + "、".join(field_label(key) for key in analysis.get(group, ()))
                 for group, label in (("provisional", "基于当前读数"), ("missing", "缺项"), ("conflicts", "冲突"))
                 if analysis.get(group))


class StableReadings:
    """Debounce one frame within a hand, never across gaps or conflicting evidence."""

    def __init__(self):
        self.accepted = {}
        self.pending = {}
        self.boundary = ()
        self.frame = None
        self.capture_ns = self.valid_until_ns = None
        self.occupants = {}
        self.withdrawn = set()

    def update(self, readings, confirmed=(), *, desktop=False):
        if (not readings or readings.get("surface") not in (None, "table")
                or readings.get("status", "ok") != "ok" or not readings.get("current", True)
                or readings.get("state_status", "ok") not in ("ok", "amount_unconfirmed")):
            self.__init__()
            return {}
        frame = readings["frame"]
        boundary = tuple(readings["boundary"])
        now = readings.get("capture_ns")
        expires = readings.get("valid_until_ns")
        if now is not None and expires is not None and now >= expires:
            self.__init__()
            return {}
        if (boundary != self.boundary or now is not None and self.capture_ns is not None and
                (now < self.capture_ns or now >= self.valid_until_ns)):
            self.__init__()
        self.boundary = boundary
        if frame != self.frame or self.capture_ns is None:
            self.capture_ns = now
            if now is not None:
                self.valid_until_ns = expires or now + 2_000_000_000
        changed = False

        def stable(key, item, reset=False):
            nonlocal changed
            old = self.accepted.get(key)
            restored = ("squid86","squid101")
            if not desktop and (item.get("source") in restored or old and old.get("source") in restored):
                # Never hold a recovered badge after its evidence has disappeared.
                reset = True
            money = key in ("pot.total", "pot.collected", "hero.call_cost") or (
                isinstance(key, tuple) and key[1] in ("bet", "stack"))
            independent_stack = (desktop and isinstance(key, tuple) and key[1] == "stack"
                                 and item.get("status") == "known" and item.get("source","frame") == "frame"
                                 and item.get("evidence",frame) == frame and not item.get("held"))
            if money and (readings.get("money_conflict") and not independent_stack or
                          item["value"] is not None and (type(item["value"]) is not int or item["value"] < 0)):
                item = {**item, "value": None, "status": "conflict"}
            if item["status"] in ("conflict", "unknown") or item["value"] is None:
                item = {**item, "value": None,
                        "status": "conflict" if item["status"] == "conflict" else "unknown"}
                item.pop("prior_contribution", None)

            value = item["value"], item.get("prior_contribution")
            previous = self.pending.get(key)
            known = item["status"] == "known"
            if desktop:
                # Never promote an old value to a new frame. After a change or
                # occlusion, require two matching fresh reads unless independently
                # confirmed (observed chip movement or a verified badge proof).
                badge = isinstance(key,tuple) and key[1]=="squid"
                counter = key=="squid.remaining"
                dynamic = money or badge or counter
                if badge and value[0] not in ("present","absent"):
                    known = False
                if counter and (type(value[0]) is not int or value[0]<0):
                    known = False
                same = (key not in self.withdrawn and old is not None and old["status"]=="known"
                        and value==(old["value"],old.get("prior_contribution")))
                self.withdrawn.discard(key)
                verified = key in confirmed or item.get("source") in restored or (badge or counter) and proof
                if dynamic and known and old is not None and not (same or reset or verified):
                    repeated = (previous and previous[0]!=frame and previous[1]==value
                                and (now is None or previous[2] is not None and now>previous[2]))
                    if not repeated:
                        known = False
                        self.pending[key] = frame,value,now
                    else:
                        self.pending.pop(key,None)
                else:
                    self.pending.pop(key,None)
                if dynamic and not known:
                    item = dict(item,value=None,status="unknown")
                    item.pop("prior_contribution",None)
                self.accepted[key] = item
                if old is None or (old["value"],old["status"]) != (item["value"],item["status"]):
                    changed = True
                return item
            if not reset and old is not None and item["status"] != "conflict":
                if (value == (old["value"], old.get("prior_contribution")) and
                        item["status"] == old["status"] and not old.get("held")):
                    self.pending.pop(key, None)
                    return old
                if known and (key in confirmed or old.get("held") and value[0] == old["value"]
                              or previous and previous[0] != frame and previous[1] == value):
                    self.pending.pop(key, None)
                elif previous and previous[0] == frame:
                    return old
                elif previous is None and old["status"] == "known":
                    self.pending[key] = frame, value if known else None
                    if known:
                        return old
                    item = {**old, "held": True, "status": "provisional"}
                    item.pop("prior_contribution", None)
                elif known:
                    # Inconsistent digits cannot keep the last accepted amount alive.
                    self.pending[key] = frame, value
                    item = {**item, "status": "provisional"}
                else:
                    self.pending.pop(key, None)
            else:
                self.pending.pop(key, None)
            self.accepted[key] = item
            changed = True
            return item

        # Counter and all eight direct marks form one proof. Debouncing
        # only some of them would display an impossible mixed-frame total.
        proof = readings["seats"][0]["squid"].get("source")=="squid101" if readings.get("seats") else False
        table = {key: stable(key, item, proof and key=="squid.remaining")
                 for key, item in readings["table"].items()}
        seats = []
        for row in readings["seats"]:
            seat = row["seat"]
            identity = row["identity"]
            occupied = readings.get("occupied")
            player = getattr(identity, "player", None)
            name = getattr(identity, "name", None) or getattr(identity, "raw", None)
            if identity is None and row.get("name", {}).get("status") == "known":
                name = row["name"]["value"]
            occupant = (occupied[seat-1] if occupied else None,
                        player if player is not None else name,
                        getattr(identity, "status", None))
            before = self.occupants.get(seat)
            occupant_changed = before != occupant
            if desktop and before:
                # A transient missing name or occupied flag is not a new
                # player. Do not let this bypass the amount confirmation.
                occupant_changed = (before[0] is False or occupant[0] is False or
                                    before[1] is not None and occupant[1] is not None and before[1]!=occupant[1])
            self.occupants[seat] = occupant
            if desktop and (seat,"stack") in confirmed:
                # A route confirms the wager but a stack animation can still
                # be counting down. Only bypass on a matching chip debit.
                old_stack = self.accepted.get((seat,"stack"),{}).get("value")
                old_bet = self.accepted.get((seat,"bet"),{}).get("value")
                stack,bet = row["stack"]["value"],row["bet"]["value"]
                if bet is None and readings.get("display195") and len(readings["display195"])==9:
                    bet = readings["display195"][seat-1]
                if not (all(type(x) is int for x in (old_stack,old_bet,stack,bet))
                        and old_stack-stack==bet-old_bet>0):
                    confirmed = tuple(k for k in confirmed if k!=(seat,"stack"))
                    self.withdrawn.add((seat,"stack"))
            seat_readings = {key: stable((seat, key), row[key], occupant_changed or proof and key=="squid")
                             for key in ("bet", "stack", "squid")}
            seats.append({**row, **seat_readings})
        self.frame = frame
        return {**readings, "table": table, "seats": seats, "changed": changed}


def set_changed(var, text):
    if var.get() != text:
        var.set(text)


class HandPositions:
    def __init__(self, ante):
        self.ante = ante
        self.hand = None
        self.positions = {}

    def update(self, readings):
        if not readings or readings.get("surface") == "lobby":
            self.hand, self.positions = None, {}
            return self.positions
        source, table, hand, street = readings["boundary"]
        if hand is None:
            return self.positions
        key = source, table, hand
        if key != self.hand:
            self.hand, self.positions = key, {}
        if len(self.positions) > 1:
            return self.positions
        dealer = readings["table"]["dealer"]
        if dealer["status"] != "known" or dealer["value"] not in CLOCKWISE_SEATS:
            return self.positions
        button = dealer["value"]
        self.positions = {button: "BTN"}
        occupied = readings.get("occupied")
        collected = readings["table"]["pot.collected"]
        if street!="preflop" or not occupied or collected["status"]!="known":
            return self.positions
        amount=collected["value"]
        if type(amount) is not int or amount%self.ante:
            return self.positions
        dealt_count=amount//self.ante
        wagers = {row["seat"]:row["bet"]["value"] for row in readings["seats"]
                   if row["bet"]["status"]=="known"}
        excluded=set(readings.get("not_dealt",()))
        must={seat for seat, value in enumerate(occupied,1) if value is True}-excluded
        possible={seat for seat, value in enumerate(occupied,1) if value is not False}-excluded
        must|={button}|{seat for seat,value in wagers.items() if type(value) is int and value>0}
        if not must<=possible or not 2<=dealt_count<=9:
            return self.positions
        if len(must)==dealt_count:
            dealt=must
        elif len(possible)==dealt_count and len(must)<dealt_count:
            dealt=possible
        else:
            return self.positions
        sb,bb = blind_seats(button,dealt)
        positive=[(seat,value) for seat,value in wagers.items() if type(value) is int and value>0]
        # If the frame visibly contains only the forced posts, their seats must agree.
        if len(wagers)==9 and sorted(value for _,value in positive)==[self.ante,2*self.ante]:
            if dict(positive)!={sb:self.ante,bb:2*self.ante}:
                return self.positions
        self.positions = positions_by_seat(button,dealt)
        return self.positions


def _independent192(original):
    """Isolate current screen fields from hand history and calculated references."""
    frame = original["frame"]

    def direct(item, kind):
        amount = kind in ("bet","stack","pot.total","pot.collected","squid.remaining")
        value = item.get("value")
        if (item.get("status") != "known" or value is None
                or item.get("frame",frame)!=frame or item.get("evidence",frame)!=frame
                or item.get("source","frame")!="frame"
                or item.get("held") or item.get("prior_contribution")
                or (amount and (type(value) is not int or value<0))
                or (kind=="squid" and value not in ("present","absent"))
                or (original.get("money_conflict") and kind in ("pot.total","pot.collected","bet"))):
            return {"status":"unknown","value":None}
        return dict(item)

    table = {key:direct(item,key) for key,item in original["table"].items()}
    seats = [dict(row,reference=None,**{key:direct(row[key],key) for key in FIELDS})
             for row in original["seats"]]
    return dict(original,table=table,seats=seats)


def _direct_deal199(raw, history, now):
    """Switch to a fresh independent frame late in a slow card animation."""
    frame = raw.get("frame")
    if (raw.get("state_status") != "board_in_transition" or not frame
            or any(raw["boundary"][2:]) or raw.get("money_conflict")
            or history.until is None or history.until - now > MAX_AGE // 2
            or len(raw["seats"]) != 9):
        return False
    for row in raw["seats"]:
        for key in ("stack", "squid"):
            item = row[key]
            if (item.get("source") != "frame" or item.get("evidence") != frame
                    or item.get("frame") != frame or item.get("status") != "known"
                    or item.get("held") or item.get("prior_contribution")
                    or item.get("value") is None or (item.get("raw") or {}).get("value") != item["value"]):
                return False
    return True


SEAT_STATUS215 = {"active": "在局", "folded": "弃牌", "all_in": "全下",
                  "empty": "空座", "not_dealt": "未发牌", "unknown": "待确认"}


class TableReadouts:
    def __init__(self, parent, edit, *, seat_order=tuple(range(1, 10)), position_ante=None):
        self.seat_order = seat_order
        self.hand_positions = HandPositions(position_ante) if position_ante is not None else None
        self._labels187 = {}
        self.frame = ttk.LabelFrame(parent, text="牌桌读数", padding=(10, 6))
        self.frame.pack(fill="x", pady=(0, 10))
        self.stable = StableReadings()
        self.head = tk.StringVar()
        self.source = tk.StringVar()
        self.advice = tk.StringVar()
        if self.hand_positions is not None:
            # Header columns stay put when a digit changes or is withdrawn.
            # Desktop analysis occupies one fixed row and never resizes the table.
            self.header_cells = tuple(tk.StringVar() for _ in range(4))
            bar = ttk.Frame(self.frame)
            bar.grid(row=0, column=0, columnspan=9, sticky="ew")
            for i,(var,weight) in enumerate(zip(self.header_cells,(2,4,2,2))):
                bar.columnconfigure(i,weight=weight,uniform="readouts")
                field = ttk.Label(bar,textvariable=var,width=1)
                field.grid(row=0,column=i,sticky="ew")
                if i>=2:
                    self._labels187[(POT,COUNTER)[i-2]] = field
            for row,var in enumerate((self.source,self.advice),1):
                ttk.Label(self.frame,textvariable=var,width=1).grid(row=row,column=0,columnspan=9,sticky="ew")
        else:
            for row,var in enumerate((self.head,self.source,self.advice)):
                ttk.Label(self.frame,textvariable=var,wraplength=870 if row==2 else 0).grid(
                    row=row,column=0,columnspan=7,sticky="w")
        labels = ("座位", "玩家与可用历史", "本街下注", "后手", "鱿鱼", "本次参考")
        if self.hand_positions is not None:
            labels += ("位置", "状态")
        self.statuses215 = []
        for col, label in enumerate((*labels, "")):
            ttk.Label(self.frame, text=label).grid(row=3, column=col, sticky="w", padx=(0, 10), pady=(6, 2))
        self.values, self.buttons, self.positions = [], [], []
        for seat, internal in enumerate(self.seat_order, 1):
            row = seat+3
            ttk.Label(self.frame, text=str(seat)).grid(row=row, column=0, sticky="w")
            values = tuple(tk.StringVar() for _ in range(5))
            widths = (29, 16, 12, 9, 17 if self.hand_positions is not None else 21)
            for col, (var, width) in enumerate(zip(values, widths), 1):
                field = ttk.Label(self.frame,textvariable=var,width=width)
                field.grid(row=row,column=col,sticky="w")
                if 2<=col<=4:
                    self._labels187[internal,FIELDS[col-2]] = field
            button = ttk.Button(self.frame, text="纠正玩家", command=lambda number=internal: edit(number))
            if self.hand_positions is not None:
                position = tk.StringVar()
                ttk.Label(self.frame, textvariable=position, width=7).grid(row=row, column=6, sticky="w")
                self.positions.append(position)
                status = tk.StringVar()
                ttk.Label(self.frame, textvariable=status, width=7).grid(row=row, column=7, sticky="w")
                self.statuses215.append(status)
            button.grid(row=row, column=len(labels), sticky="w")
            self.values.append(values)
            self.buttons.append(button)
        self.update({}, lambda _: False)

    def enable187(self, clock=None):
        """Enable only on the live desktop; timestamps use the capture clock."""
        from time import perf_counter_ns
        self.history187 = DisplayHistory(getattr(self,"_labels187",{}),clock or perf_counter_ns)

    def _empty187(self, keys):
        if not keys:
            return
        for seat,values in zip(self.seat_order,self.values):
            for i,key in enumerate(FIELDS,1):
                if (seat,key) in keys:
                    set_changed(values[i],"—")
        if POT in keys or COUNTER in keys:
            h = list(self._parts186)
            if POT in keys:
                h[2] = "总底池 —"
            if COUNTER in keys:
                h[3] = "剩余鱿鱼 —"
            self._heading(h)

    def expire187(self, now_ns):
        history = getattr(self,"history187",None)
        if history is None:
            return None
        if history.independent_until is not None:
            if now_ns >= history.independent_until:
                self.reset187()
                return None
            return history.independent_until
        expired,deadline = history.expire(now_ns)
        self._empty187(set(expired))
        return deadline

    def forget187(self,seats):
        history = getattr(self,"history187",None)
        if history is None:
            return
        for seat in seats:
            history.forget(seat)
            for var in self.values[self.seat_order.index(seat)][1:]:
                set_changed(var,"—")

    def _editor_state198(self, seat, button, fallback=False):
        # The seat can outlive a revoked amount or expired recommendation.
        allowed = getattr(self, "editor198", None)
        active = allowed(seat) if allowed is not None else fallback
        state = "normal" if active else "disabled"
        if str(button.cget("state")) != state:
            button.configure(state=state)

    def refresh_edit198(self, labels, can_edit):
        for seat, values, button in zip(self.seat_order, self.values, self.buttons):
            if labels:
                set_changed(values[0], labels[seat-1])
            self._editor_state198(seat, button, can_edit(seat))

    def _statuses215(self, statuses=()):
        for seat, var in zip(self.seat_order, getattr(self, "statuses215", ())):
            text = SEAT_STATUS215.get(statuses[seat-1], "待确认") if statuses else "—"
            set_changed(var, text)

    def reset187(self):
        self._statuses215()
        history = getattr(self,"history187",None)
        if history is None:
            return
        history.clear()
        self._heading(("等待可用牌桌画面","","",""))
        set_changed(self.source,"")
        set_changed(self.advice,"")
        for seat,values,button in zip(self.seat_order,self.values,self.buttons):
            for var in values[1:]:
                set_changed(var,"—")
            self._editor_state198(seat, button)
        for pos in getattr(self,"positions",()):
            set_changed(pos,"—")

    def hold187(self,street=False,settled=False,candidate=False):
        self._statuses215()
        for pos in getattr(self,"positions",()):
            set_changed(pos,"—")
        history = getattr(self,"history187",None)
        if history is None:
            return
        self.expire187(history.clock())
        # Unbound values never become grey history, even during an animation.
        history.independent_until = None
        history.missing202.clear()
        history.candidate |= candidate
        history.settled |= settled
        if street:
            history.drop_wagers()
        set_changed(self.advice,"")
        # No calculated reference, cards or action survives a lost frame.
        parts = ("本方 —","公共牌 —",history.previous(POT,"总底池 —"),
                 history.previous(COUNTER,"剩余鱿鱼 —"))
        self._heading(parts)
        set_changed(self.source,LEGEND)
        for seat,values,button in zip(self.seat_order,self.values,self.buttons):
            for i,key in enumerate(FIELDS,1):
                set_changed(values[i],history.previous((seat,key),"—"))
            set_changed(values[4],"—")
            self._editor_state198(seat, button)

    def _prepare187(self, original, labels):
        history = self.history187
        now = history.clock()
        self.expire187(now)
        boundary = original.get("boundary") or ()
        stamp = original.get("capture_ns")
        deadline = original.get("valid_until_ns")
        if type(stamp) is int:
            deadline = min(stamp+MAX_AGE, deadline if type(deadline) is int else stamp+MAX_AGE)
        status = original.get("state_status","ok")
        current = history.hand
        if (len(boundary)!=4 or original.get("surface")!="table" or original.get("status","ok")!="ok"
                or type(stamp) is not int or not stamp <= now < deadline
                or history.stamp is not None and stamp < history.stamp
                or not original.get("current",True)
                or current and (boundary[0]!=current[0] or
                    boundary[1] is not None and current[1] is not None and boundary[1]!=current[1])):
            self.reset187()
            return False

        same = current is not None and boundary[2] in (None,current[2])
        if current and not same or current is None and boundary[2] and status=='ok':
            history.clear()
        for seat,values in zip(self.seat_order,self.values):
            row = original["seats"][seat-1]
            occupied = original.get("occupied")
            vacant = (getattr(row.get("identity"),"status",None)=="empty" or
                      occupied and occupied[seat-1] is False)
            label = labels[seat-1] if labels else None
            history.seat(seat,label,vacant)
            if label:
                set_changed(values[0],label)
        from .continuity197 import dealing
        if (not history.settled and not history.candidate and current and same
                and history.saved and any(c.until > now+400_000_000 for c in history.saved.values())
              and not _direct_deal199(original, history, now) and (dealing(original) or status=="key_field_unconfirmed"
                and not boundary[2] and not any(isinstance(original["table"][f"board.{i}"]["value"],str) for i in range(1,6)))):
            # A half-dealt board is not a fresh betting round. Keep the
            # previous stack/mark deadlines, retire all wagers immediately.
            self.hold187(street=True)
            return False
        if (not history.settled and not history.candidate
                and (not boundary[2] or not boundary[3])
                and status in ("ok","amount_unconfirmed","awaiting_confirmation",
                               "key_field_unconfirmed","opening_evidence_unconfirmed","board_in_transition")):
            history.independent(stamp,deadline)
            return True
        if (status in ("settlement_candidate","hand_settled","awaiting_confirmation",
                       "board_in_transition","key_field_unconfirmed","opening_evidence_unconfirmed")
                or history.settled or history.candidate and status!="ok"):
            self.hold187(street=status=="board_in_transition",candidate=status=="settlement_candidate",
                         settled=status=="hand_settled")
            return False
        if status not in ("ok","amount_unconfirmed") or not boundary[2] or not boundary[3]:
            self.reset187()
            return False
        if original.get("money_conflict"):
            history.missing202.clear()
        history.begin(boundary,stamp,deadline)
        return True

    def _heading(self,parts):
        self._parts186 = parts
        set_changed(self.head, "    ".join(parts).strip())
        for cell,text in zip(getattr(self,"header_cells",()),parts):
            set_changed(cell,text)

    def hide_wagers196(self, touched=None):
        history = self.history187
        history.drop_wagers()
        for seat, values in zip(self.seat_order, self.values):
            if touched is not None and seat not in touched and values[1].get() == "0":
                history.shade((seat, "bet"), True)
                continue
            history.shade((seat, "bet"), False)
            set_changed(values[1], "—")

    def hide_board186(self):
        """A board crop changed without a confirmed change of street."""
        parts = getattr(self,"_parts186",())
        if len(parts)==4 and parts[1]:
            self._heading((parts[0],"公共牌 待确认",*parts[2:]))

    def revoke186(self,seats,*,hide_pot=True):
        """Same hand, street and source only. No new evidence or timer."""
        self._statuses215()
        if getattr(self, "_locks218", None):
            self._empty187(self._locks218)
            self._locks218 = {}
        history = getattr(self,"history187",None)
        if history:
            self.expire187(history.clock())
        withdrawn = {"hero.call_cost"}
        if hide_pot:
            withdrawn.update(("pot.total","pot.collected"))
        withdrawn.update((seat,key) for seat in seats for key in ("bet","stack"))
        withdrawn.update((seat,"squid") for seat in getattr(self,"_supplements186",()))
        self.stable.withdrawn.update(withdrawn)
        if history:
            for key in withdrawn:
                history.missing202.pop(key, None)
        for key in withdrawn:
            self.stable.pending.pop(key,None)
        parts = getattr(self,"_parts186",())
        if hide_pot and len(parts)==4 and parts[2]:
            pot = history.previous(POT,"总底池 —") if history else "总底池 待确认"
            self._heading((*parts[:2],pot,parts[3]))
        set_changed(self.advice,"")
        for seat,values,button in zip(self.seat_order,self.values,self.buttons):
            if seat in seats:
                for key,var in zip(FIELDS,values[1:3]):
                    set_changed(var,history.previous((seat,key),"—") if history else "待确认")
            if seat in getattr(self,"_supplements186",()):
                set_changed(values[3],"待确认")
            set_changed(values[4],"—")
            self._editor_state198(seat, button)

    def update(self, readings, can_edit, analysis=None, *, continuous=False, confirmed=(), identity_labels=None,
               hide_pending=False):
        # A fresh frame may have usable seats even if amount/state checks
        # reject the dynamic readings. Expired frames carry no seats.
        editable = bool(identity_labels and readings.get("seats") and readings.get("current", True)
                        and readings.get("status", "ok") == "ok" and readings.get("surface") != "lobby")
        if editable and readings.get("capture_ns") is not None and readings.get("valid_until_ns") is not None:
            editable = readings["capture_ns"] < readings["valid_until_ns"]
        desktop = identity_labels is not None
        original = readings
        history = getattr(self,"history187",None)
        if history:
            if original and desktop:
                if not self._prepare187(original,identity_labels):
                    return
            else:
                history.clear()
                history = None
        independent = history is not None and history.independent_until is not None
        if independent:
            self.stable.update({})
            analysis = None
            readings = _independent192(original)
            from .continuity197 import dealing
            if dealing(original):
                readings = dict(readings, seats=[dict(row,bet={"value":None,"status":"unknown"})
                                               for row in readings["seats"]])
        elif continuous or desktop:
            if history and (self.stable.withdrawn or readings.get("display195")):
                from .cells198 import renewed
                self.stable.withdrawn.difference_update(renewed(self.stable, readings))
                if readings.get("display195"):
                    from .cells198 import debit
                    confirmed = tuple(confirmed) + debit(self.stable, readings)
            readings = self.stable.update(readings,confirmed,desktop=desktop)
        else:
            self.stable = StableReadings()
        if history and readings:
            from .digits189 import partial
            if original.get("display195") is not None and not (independent and dealing(original)):
                from .pixels195 import overlay
                readings = overlay(original, readings)
                history.digits189.clear()
                analysis = None
            else:
                readings = partial(original, readings, history.digits189)
            from .pot191 import current_total
            readings = current_total(original, readings)
            from .round193 import retire_changed_round
            retire_changed_round(history, readings)
        notes = original.get("annotations219") if desktop and readings and not independent else None
        if self.hand_positions is not None:
            # HandPositions is shared with the ledger. Feed only original
            # observations to it; never use filtered display amounts.
            self._statuses215(original.get("statuses215") if readings and
                              not independent and readings["boundary"][2] else ())
            if independent:
                positions = {}
            else:
                positions = self.hand_positions.update(original) if readings or not original else {}
            if readings and readings["boundary"][2] is None:
                positions = {}
            fixed = notes is not None and len(positions)>1 and self.hand_positions.hand == tuple(original["boundary"][:3])
            if history and readings and not fixed:
                from .button194 import display_positions
                positions = display_positions(original, positions, self.hand_positions)
            occupied = readings.get("occupied") or (None,)*9
            for seat, var in zip(self.seat_order, self.positions):
                vacant = (not fixed and occupied[seat-1] is False) or len(positions) > 1 and seat not in positions
                default = "—" if not readings or vacant else "待确认"
                text = default if vacant else positions.get(seat, default)
                if notes and notes.get("dealer") == seat:
                    text = "BTN/SB*" if text == "BTN / SB" else "BTN*"
                set_changed(var, text)
        table = readings.get("table", {})
        locks = original.get("captions218", {}) if desktop and not independent and table else {}
        self._locks218 = locks
        if not table:
            self._heading(("等待可用牌桌画面","","",""))
            set_changed(self.source, "")
        else:
            def card(key):
                return f"{notes[key]}*" if notes and key in notes else shown(table[key])
            hero = " ".join(card(f"hero.{i}") for i in (1, 2))
            board = " ".join(card(f"board.{i}") for i in range(1, 6))
            pot = f"总底池 {shown(table['pot.total'])}"
            fish = locks.get(COUNTER, f"剩余鱿鱼 {shown(table['squid.remaining'])}")
            if history:
                pot = history.caption(POT,table["pot.total"],pot)
                fish = history.caption(COUNTER, {"source":"squid218"} if COUNTER in locks
                                       else table["squid.remaining"], fish)
                if pot=="—":
                    pot = "总底池 —"
                if fish=="—":
                    fish = "剩余鱿鱼 —"
            self._heading((f"本方 {hero}",f"公共牌 {board}",pot,fish))
            source = "实时读数 · 金额变化后重新核对" if desktop else f"证据帧 {readings['frame']}"
            if independent:
                set_changed(self.source, "手牌或街次待确认 · 仅显示本帧读数，不参与建议")
            else:
                legend = LEGEND if history else source
                if notes:
                    legend += " · * 沿用本手已确认读数"
                set_changed(self.source, legend + (" · （沿）沿用本轮鱿鱼账本" if locks else ""))
        seats = readings.get("seats", ())
        self._supplements186 = {r["seat"] for r in seats if r["squid"].get("source") in ("squid86","squid101")}
        if desktop and (not readings or readings.get("money_conflict") or readings.get("state_status","ok")!="ok"
                        or self.stable.pending or table and table["pot.total"]["status"]!="known"):
            analysis = None
        analysis = analysis or {}
        order = analysis.get("candidate_order")
        moves = {"call": "跟注", "fold": "弃牌", "check": "过牌", "raise": "加注", "bet": "下注"}
        advice = "离线建议  " + " / ".join(" = ".join(moves.get(action, action) for action in tie)
                                          for tie in order) if order else (
            "离线建议待定" if readings and not hide_pending else "")
        if analysis.get("call_cost") is not None:
            advice += f"    跟注金额 {analysis['call_cost']}"
            if analysis.get("price", {}).get("source") == "call_button":
                advice += "（按钮读数）"
        threshold = analysis.get("price", {}).get("gross_equity_if_full_pot_eligible")
        if threshold is not None and not order:
            advice += f"    可赢全池时，抽水前门槛 {float(threshold):.1%}"
        set_changed(self.advice, "    ".join(item for item in (advice.strip(), *advice_notes(analysis)) if item))
        for seat, values, button in zip(self.seat_order, self.values, self.buttons):
            row = seats[seat-1] if seats else None
            if row:
                identity = row["identity"]
                ref = row["reference"]
                bet = shown(row["bet"])
                if row["bet"]["status"] == "known" and row["bet"].get("prior_contribution"):
                    bet = f"账本 {row['bet']['prior_contribution']['amount']}（画面缺失）"
                label = identity.display if identity else "待确认"
                if not desktop and not continuous and row["name"]["status"] == "conflict" and (not identity or identity.status == "pending"):
                    label = "昵称冲突 · 待确认"
                elif not desktop and not continuous and row["name"]["status"] == "provisional" and (not identity or identity.status == "pending"):
                    label = shown(row["name"]) + " · 待确认"
                vacant = identity is not None and identity.status == "empty"
                texts = (label, bet, "—" if vacant else shown(row["stack"]),
                         "—" if vacant else shown(row["squid"]), f"{ref['metric']} {ref['samples']} 样本" if ref else "—")
            else:
                texts = ("—",)*5
            if desktop:
                label = identity_labels[seat-1] if identity_labels else "—"
                occupancy = readings.get("occupied")
                absent = row and (vacant or occupancy and occupancy[seat-1] is False)
                if row and not absent and (seat,"squid") in locks:
                    texts = (*texts[:3], locks[seat,"squid"], texts[4])
                if history and row and not absent:
                    captions = []
                    for key, text in zip(FIELDS, texts[1:4]):
                        item = row[key]
                        if (seat,key) in locks:
                            item = {"source":"squid218"}
                        if key in ("bet","stack") and not independent and not original.get("money_conflict"):
                            source = original["seats"][seat-1][key]
                            recovered = history.amount202((seat,key), item, source, original["frame"])
                            if recovered is not item:
                                item, text = recovered, shown(recovered)
                        captions.append(history.caption((seat,key),item,text,frame=original["frame"]))
                    texts = (label,*captions,texts[4])
                else:
                    texts = (label,"—","—","—","—") if absent else (label,*texts[1:])
            for var, text in zip(values, texts):
                set_changed(var, text)
            enabled = editable if identity_labels is not None else row is not None
            self._editor_state198(seat, button, enabled and not getattr(self,"editor198",None) and can_edit(seat))


def edit_player(parent, identities, seat, refresh, *, display_seat=None, token198=None):
    display_seat = display_seat or seat
    dialog = tk.Toplevel(parent)
    dialog.title(f"纠正玩家 · {display_seat} 号位")
    dialog.transient(parent)
    dialog.grab_set()
    box = ttk.Frame(dialog, padding=14)
    box.pack(fill="both", expand=True)
    frame = identities.frame.frame_id
    identity = identities.rows()[seat-1]
    original = identities.frame.fields.get(f"seat.{seat}.name", Field())
    visual = identities.frame.fields.get(f"seat.{seat}.name_candidates", Field()).value or ()
    ttk.Label(box, text=f"{display_seat} 号位　原始昵称：{identity.raw or original.value or '未读出'}").pack(anchor="w")
    if visual:
        ttk.Label(box, text="识别候选　" + "、".join(label for label, _ in visual)).pack(anchor="w")
    ttk.Label(box, text=f"证据帧 {frame}").pack(anchor="w")
    query = tk.StringVar(value=identity.raw or "")
    search = ttk.Entry(box, textvariable=query, width=48)
    search.pack(fill="x", pady=(8, 4))
    results = tk.Listbox(box, height=6, exportselection=False)
    results.pack(fill="both", expand=True)
    candidates = []

    def populate(*_):
        candidates[:] = identities.directory.search(query.get())
        results.delete(0, "end")
        for player, hit in candidates:
            name, hands = identities.directory.players[player]
            results.insert("end", f"{name}（{hands}手）" + (f"　别名 {hit}" if hit != name else ""))

    query.trace_add("write", populate)
    populate()
    alias = tk.StringVar()
    ttk.Label(box, text="已核实的原始别名（仅用于永久保存）").pack(anchor="w", pady=(8, 0))
    ttk.Entry(box, textvariable=alias).pack(fill="x")
    buttons = ttk.Frame(box)
    buttons.pack(fill="x", pady=(8, 0))

    def selected():
        indexes = results.curselection()
        if not indexes:
            raise ValueError("请从候选列表选择玩家。")
        return candidates[indexes[0]][0]

    opts = {} if token198 is None else dict(token198=token198)

    def validate(permanent=False):
        if token198 is None:
            if identities.frame.frame_id != frame or not identities.can_edit(seat):
                raise ValueError("画面已切换，请重新打开该座位。")
        else:
            if not identities.valid_edit198(seat, token198):
                raise ValueError("牌桌或座位已变化，请重新选择玩家。")
            if permanent and (not identities.can_edit(seat) or not any(identities.anchors.get(seat, ()))):
                raise ValueError("身份尚待核实，可用“仅本座确认”纠正本次显示。")

    def execute(operation, *, close=False):
        try:
            validate()
            operation()
            refresh()
            if close:
                dialog.destroy()
        except (ValueError, KeyError, sqlite3.Error) as exc:
            messagebox.showerror("无法完成", str(exc), parent=dialog)

    def save():
        validate(True)
        current = identities.rows()[seat-1]
        player = current.player if current.manual and current.player is not None else selected()
        canonical = identities.directory.players[player][0]
        if not messagebox.askyesno("保存为已确认别名", f"以后将「{alias.get()}」识别为「{canonical}」？", parent=dialog):
            return
        validate(True)
        identities.directory.save_alias(alias.get(), player, {"frame": frame, "seat": seat,
                                                               "raw": asdict(original), "candidates": visual,
                                                               "table": identities.value("table_id")})
        identities.change(seat, player, **opts)

    ttk.Button(buttons, text="仅本座确认", command=lambda: execute(
        lambda: identities.change(seat, selected(), **opts), close=True)).pack(side="left")
    ttk.Button(buttons, text="确认为新对手", command=lambda: execute(
        lambda: identities.change(seat, new_name=query.get(), **opts), close=True)).pack(side="left")
    ttk.Button(buttons, text="撤销纠正", command=lambda: execute(
        lambda: identities.undo(seat, **opts), close=True)).pack(side="left")
    ttk.Button(buttons, text="保存为已确认别名", command=lambda: execute(save, close=True)).pack(side="left")
    search.focus_set()
    return dialog
