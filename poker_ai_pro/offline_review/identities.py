"""Reviewed history counts and replay-local occupant corrections."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from typing import Callable
import unicodedata

import numpy as np

from ..history.store import assert_history, confirm_alias, connect, json_text, transaction
from ..history.profiles import samples
from .review import CONFIDENCE


PLATFORM = "wepoker"


def key(text):
    return unicodedata.normalize("NFKC", text).casefold()


class HistoryDirectory:
    def __init__(self, path):
        self.path = path
        self.reload()

    def reload(self):
        self.labels, self.players, self.profiles = {}, {}, {}
        if self.path is None:
            return
        with closing(connect(self.path, read_only=True)) as db:
            if assert_history(db) < 2:
                raise ValueError("The identity database needs history schema 2.")
            for row in db.execute("""
                SELECT p.id,p.canonical_name,COUNT(DISTINCT h.id) AS hands
                FROM players p LEFT JOIN roster r ON r.player_id=p.id AND r.dealt IS NOT 0
                LEFT JOIN profile_hands h ON h.id=r.hand_id
                WHERE p.platform=? GROUP BY p.id""", (PLATFORM,)):
                self.players[row["id"]] = (row["canonical_name"], row["hands"])
                self.labels[row["canonical_name"]] = row["id"]
            self.labels.update(db.execute("SELECT observed_name,player_id FROM aliases WHERE platform=?",
                                          (PLATFORM,)))
            for row in db.execute("SELECT * FROM player_profiles WHERE platform=?", (PLATFORM,)):
                self.profiles[row["player_id"], row["sb"], row["bb"], row["mode"]] = dict(row)

    def search(self, text):
        search = key(text.strip())
        if not search:
            return ()
        hits = {}
        for label, player in self.labels.items():
            candidate = key(label)
            score = 3 if candidate == search else 2 if search in candidate else (
                SequenceMatcher(None, candidate, search, autojunk=False).ratio()
                if min(len(candidate), len(search)) >= 3 else 0)
            if score >= .70 and (player not in hits or hits[player][0] < score):
                hits[player] = (score, label)
        return tuple((player, label) for player, (_, label) in
                     sorted(hits.items(), key=lambda hit: (-hit[1][0], self.players[hit[0]][0]))[:20])

    def prior_at(self, player, group, source_hash):
        if self.path is None or player is None or not source_hash or not group:
            return None
        end = datetime.fromisoformat(group["decision_utc"].replace("Z", "+00:00"))
        if end.utcoffset() != timedelta(0):
            raise ValueError("Range history requires an explicit UTC decision timestamp.")
        with closing(connect(self.path, read_only=True)) as db:
            row = db.execute("""
                SELECT SUM(o.vpip), SUM(o.pfr), COUNT(*)
                FROM profile_hands h JOIN sources s ON h.source_id=s.id
                JOIN roster r ON r.hand_id=h.id
                JOIN preflop_opportunities o ON o.hand_id=h.id AND o.roster_ordinal=r.ordinal
                WHERE r.player_id=? AND h.sb=? AND h.bb=? AND h.mode=? AND s.sha256<>?
                AND json_valid(h.raw_json)
                AND (json_extract(h.raw_json,'$.ended_utc') LIKE '%Z'
                     OR json_extract(h.raw_json,'$.ended_utc') LIKE '%+00:00')
                AND julianday(json_extract(h.raw_json,'$.ended_utc')) < julianday(?)
                """, (player, group["sb"], group["bb"], group["mode"], source_hash, end.isoformat())).fetchone()
            decisions = {role: [] for role in ("limper", "big_blind")}
            for hand in samples(db, player=player, platform=PLATFORM, exclude_sha=source_hash,
                                game=(group["sb"], group["bb"], group["mode"]), before_utc=end.isoformat()):
                if hand["response"]:
                    role, kind = hand["response"]
                    decisions[role].append((hand["id"], hand["source_id"], kind))
        return {"vpip": (row[0], row[2]), "pfr": (row[1], row[2]),
                "first_raise": decisions} if row[2] else None

    def save_alias(self, alias, player, evidence):
        alias = alias.strip()
        if not self.path or player not in self.players or not alias:
            raise ValueError("请填写已核实的原始别名，并选择数据库玩家。")
        canonical = self.players[player][0]
        with transaction(self.path) as db:
            owner = db.execute("SELECT id FROM players WHERE platform=? AND canonical_name=?",
                               (PLATFORM, alias)).fetchone()
            if owner:
                raise ValueError("该昵称已有独立档案。请先在历史库审核，避免自动合并。")
            confirm_alias(db, PLATFORM, alias, canonical, json_text(evidence))
        self.reload()


@dataclass(frozen=True)
class SeatIdentity:
    raw: str | None = None
    status: str = "pending"
    player: int | None = None
    name: str | None = None
    hands: int | None = None
    candidates: tuple = ()
    manual: bool = False

    @property
    def display(self):
        if self.status == "empty":
            return "空座"
        if self.status == "new_read":
            return f"{self.name}（0）"
        if self.name is not None and self.hands is not None:
            return f"{self.name}（{self.hands}手）"
        return f"{self.raw} · 待确认" if self.raw else "待确认"


@dataclass(frozen=True)
class Correction:
    player: int | None
    name: str
    signature: str | None
    raw: str | None


@dataclass(frozen=True)
class SeatEdit198:
    owner: object
    seat: int
    room: tuple
    generation: int
    active: Callable[[int], bool] | None


def avatar_match(first, second):
    if not first or not second:
        return None
    try:
        a, b = (np.frombuffer(bytes.fromhex(value), dtype=np.uint8).astype(float) for value in (first, second))
    except (ValueError,TypeError):
        return None
    if a.shape != b.shape or a.size<2 or a.std() < 5 or b.std() < 5:
        return None
    score = np.corrcoef(a, b)[0, 1]
    return True if score >= .83 else False if score <= .65 else None


# These ribbons cover the nickname or the portrait. They are never evidence
# of a new occupant, even if two OCR passes see exactly the same text.
_RIBBONS = frozenset((
    "弃牌", "让牌", "过牌", "加注", "跟注", "下注", "全下", "全押", "托管", "计牌",
    "离座", "暂离", "等待", "休息中", "等待入座", "买入中", "等待审核",
    "fold", "check", "bet", "call", "raise", "allin", "all-in",
))


def _same_flank(first, second):
    """A timer can dim only one half of the H5 portrait. Veto a replacement
    when a side still agrees after scaling. Never use this to verify a player.
    """
    if len(first)!=240 or len(second)!=240:
        return False
    a,b=(np.frombuffer(bytes.fromhex(value),dtype=np.uint8).astype(float).reshape(12,10)
         for value in (first,second))
    for start in (0,5):
        x,y=a[:,start:start+5],b[:,start:start+5]
        ratio=np.median(y/np.maximum(x,1))
        if .45<=ratio<=2.2 and np.count_nonzero(np.abs(y-ratio*x)<=5)>=45:
            return True
    return False


class SeatIdentities:
    def __init__(self, directory, *, lock_until_restart=False, panel_names=False):
        self.lock_until_restart = lock_until_restart
        self.panel_names = panel_names
        self.playback_snapshot = False
        self.directory = directory
        self.room = None
        self.frame = None
        self.anchors = {}
        self.corrections = {}
        self.playback = False
        self.occupants = {}
        self.transitions = {}
        self.rescan_seats = set()
        self.changed_seats = set()
        self.room_changed = False
        self._held = set()
        self._reads = {}
        self._retry = {}
        self._tick = 0
        self._last_frame = None
        self._seat_rows = {}
        self._name_ink = {}
        self.occupant_generation = [0] * 10
        # A new arrival can be corrected before two clean frames confirm it.
        # These display-only choices must never participate in roster matching.
        self._arrivals199 = {}
        self._edit_generation199 = [0] * 10
        self._proof260 = {}

    def start_playback(self, *, resume=False):
        self._proof260.clear()
        if resume and self.panel_names and self.lock_until_restart and self.playback:
            self.transitions.clear()
            self._last_frame = None
            self.playback_snapshot = False
            self._reads.clear()
            self.changed_seats.clear()
            self.rescan_seats.clear()
            self._edit_generation199 = [x + 1 for x in self._edit_generation199]
            return
        self.playback = True
        self.playback_snapshot = False
        self._seat_rows.clear()
        self._name_ink.clear()
        self.occupant_generation = [x + 1 for x in self.occupant_generation]
        self._arrivals199.clear()
        self._edit_generation199 = [x + 1 for x in self._edit_generation199]
        self.anchors.clear()
        self.corrections.clear()
        self.occupants.clear()
        self.transitions.clear()
        self.rescan_seats.clear()
        self.room = None
        self._held.clear()
        self._reads.clear()
        self._retry.clear()
        self._last_frame = None
        self._tick = 0
        self.changed_seats.clear()
        self.room_changed = False

    def unlocked260(self):
        return {s for s in range(1,10) if not self.anchors.get(s,(None,))[0]
                and not self.corrections.get(s) and not self._arrivals199.get(s)}

    def _persistent260(self, key, value):
        """Require independent, contiguous observations to retire a caption."""
        now, frame = self.frame.capture_ns, self.frame.frame_id
        previous = self._proof260.get(key)
        if previous and previous[0] == value:
            _, since, last, last_frame, count = previous
            if frame == last_frame or now == last:
                return False
            if 0 < now-last <= 1_500_000_000:
                self._proof260[key] = value, since, now, frame, count+1
                return count+1 >= 3 and now-since >= 2_000_000_000
        self._proof260[key] = value, now, now, frame, 1
        return False

    def _quarantine260(self, target):
        self.transitions.clear()
        self._reads.clear()
        for s in range(1,10):
            self._proof260.pop(s,None)
        self.playback_snapshot = False
        return self._persistent260("room", target)

    def update_playback(self):
        surface = self.value("surface")
        desktop = self.panel_names and self.lock_until_restart
        if surface=="lobby" or self.frame.status=="lobby":
            if desktop and not self._quarantine260("lobby"):
                return
            leaving=self.room is not None
            self.start_playback()
            self.room_changed=leaving
            if self.lock_until_restart:
                self.rescan_seats.update(range(1,10))
            return
        if self.frame.status != "ok" or (surface != "table" and not self.value("table_id")):
            self._proof260.clear()
            self.transitions.clear()
            self._reads.clear()
            return
        source = self.frame.source_id
        calibration = self.frame.calibration_id
        table = self.value("table_id")
        if self.room:
            old_source, old_table, old_calibration = self.room
            stream_changed = (source, calibration) != (old_source, old_calibration)
            if desktop and not table and (stream_changed or old_table and "room" in self._proof260):
                # An unreadable table after a possible switch cannot confirm
                # either table. Keep the visible captions without authorizing them.
                self._quarantine260("unknown")
                return
            if (not desktop and stream_changed) or (table and old_table and table != old_table):
                if desktop and not self._quarantine260(("table",table)):
                    return
                self.start_playback()
                self.room_changed=True
            elif table is None:
                table = old_table
        self._proof260.pop("room",None)
        self.room = source, table, calibration
        self.playback_snapshot = True
        if self.lock_until_restart:
            self.update_locked_seats(surface)
            return
        for seat in range(1, 10):
            prefix = f"seat.{seat}."
            occupied = self.value(prefix+"occupied")
            raw = self.value(prefix+"name")
            signature = self.value(prefix+"avatar_signature")
            previous = self.occupants.get(seat)
            anchor = self.anchors.get(seat)
            different = anchor and avatar_match(anchor[1], signature) is False
            if occupied is False:
                change = "empty" if previous is not False else None
            elif occupied is True or raw or signature:
                change = "seated" if previous is False else "replaced" if different else None
                if previous is None:
                    self.occupants[seat] = True
                    self.anchors[seat] = raw, signature
                elif previous and anchor and anchor[0] is None and raw and not different:
                    self.anchors[seat] = raw, anchor[1] or signature
            else:
                change = None
            if not change:
                self.transitions.pop(seat, None)
                continue
            earlier, count = self.transitions.get(seat, (None, 0))
            count = count+1 if earlier == change else 1
            self.transitions[seat] = change, count
            if count < 2:
                continue
            self.transitions.pop(seat, None)
            self.corrections.pop(seat, None)
            self.anchors.pop(seat, None)
            self.occupants[seat] = change != "empty"
            if change != "empty" and not raw:
                self.rescan_seats.add(seat)
            if self.occupants[seat]:
                self.anchors[seat] = raw, signature

    def _request_read(self,seat):
        # Give a missing nickname another chance, without running OCR every frame.
        attempt,due=self._retry.get(seat,(0,0))
        if self._tick>=due:
            self.rescan_seats.add(seat)
            self._retry[seat]=min(5,attempt+1),self._tick+2**attempt

    def _settle(self,seat,occupied,raw,signature):
        self._held.discard(seat)
        self._reads.pop(seat,None)
        self._retry.pop(seat,None)
        self.transitions.pop(seat,None)
        self.corrections.pop(seat,None)
        self._seat_rows.pop(seat,None)
        self._name_ink.pop(seat,None)
        self.occupant_generation[seat] += 1
        arrival = self._arrivals199.pop(seat, None)
        if not occupied or arrival is None:
            self._edit_generation199[seat] += 1
        elif arrival:
            self.corrections[seat] = arrival
            if not (raw or signature):
                self._held.add(seat)
        self.occupants[seat]=occupied
        if occupied:
            self.anchors[seat]=raw,signature
            if not raw and not arrival:
                self._request_read(seat)
        else:
            self.anchors.pop(seat,None)

    def _read_name(self,seat,raw,signature):
        field=self.frame.fields.get(f"seat.{seat}.name")
        if not raw:
            self._request_read(seat)
            return None
        # OCR uses a fixed .78 confidence even when its underlying text was
        # noisy. Wait for a matching second read, never resolve a fuzzy hit.
        if not self.panel_names and (field.reason=="nickname_ocr" or field.confidence<.84):
            old,old_signature=self._reads.get(seat,(None,None))
            if old!=raw or avatar_match(old_signature,signature) is False:
                self._reads[seat]=raw,signature
                self._request_read(seat)
                return None
        self._reads.pop(seat,None)
        self._retry.pop(seat,None)
        return raw

    def _same_name(self,seat,old,raw):
        if raw==old:
            return True
        player=self.directory.labels.get(raw)
        if player is not None and player==self.directory.labels.get(old):
            return True
        stack=self.corrections.get(seat)
        return bool(stack and (stack[-1].name==raw or (player is not None and stack[-1].player==player)))

    def _covered(self, seat, raw):
        if raw and key("".join(raw.split())) in _RIBBONS:
            return True
        if self.value("hand.settlement_banner") or self.value("hand.squid_settlement_animation"):
            return True
        for field in ("hand.action_labels", "hand.auto_play"):
            values = self.value(field)
            if isinstance(values, (tuple, list)) and len(values) >= seat and values[seat-1]:
                return True
        return False

    def _locked_seat(self,seat):
        prefix=f"seat.{seat}."
        occupied=self.value(prefix+"occupied")
        raw=self.value(prefix+"name")
        if self.panel_names and raw is None and prefix+"name" in self.frame.fields:
            # Only the editable desktop caption bypasses the OCR score.
            # Recording, avatar evidence and manual corrections stay independent.
            item=self.frame.fields[prefix+"name"]
            if "conflict" not in (item.reason or "") and item.reason!="duplicate_nickname_match":
                raw=item.value
        if not isinstance(raw,str) or not raw.strip():
            raw=None
        signature=self.value(prefix+"avatar_signature")
        previous=self.occupants.get(seat)
        old,anchor=self.anchors.get(seat,(None,None))
        kind,last_raw,last_signature,since,last=self.transitions.get(seat,(None,)*5)
        now=self.frame.capture_ns
        identified=bool(old or seat in self.corrections)
        match=avatar_match(anchor,signature)
        ink=self.value(prefix+"nickname_signature")
        covered = self._covered(seat,raw) or (occupied is not False and self.value(prefix+"stack")==0)
        if self.panel_names:
            vacancy = (occupied is False and not covered
                       and self.frame.fields[prefix+"occupied"].reason=="empty_seat_icon"
                       and self.value(prefix+"stack") is None)
            if not vacancy:
                self._proof260.pop(seat,None)
            if occupied is False and (previous is not False or seat in self._arrivals199):
                self._held.add(seat)
                self.transitions.pop(seat,None)
                if vacancy and self._persistent260(seat,"empty"):
                    if previous is False:
                        self._arrivals199.pop(seat,None)
                        self._edit_generation199[seat] += 1
                        self._held.discard(seat)
                    else:
                        self._settle(seat,False,None,None)
                    self._proof260.pop(seat,None)
                return
            if previous and identified:
                # Mask questionable recording evidence without replacing the
                # editable caption, panel profile or occupation token.
                self.transitions.pop(seat,None)
                self.rescan_seats.discard(seat)
                if (covered or occupied is not True or match is False
                        or raw and not self._same_name(seat,old,raw)
                        or not raw and match is not True):
                    self._held.add(seat)
                else:
                    self._held.discard(seat)
                return
            if previous and not identified:
                match = None
        if previous is False:
            # Do not bind an open dialog to a later arrival or to a different
            # clean portrait. The waiting ribbon itself is not a portrait.
            if (occupied is False or (not self.panel_names and not covered and kind == "seated"
                                      and avatar_match(last_signature, signature) is False)):
                if self._arrivals199.pop(seat, None) is not None:
                    self._edit_generation199[seat] += 1
            if occupied is True:
                self._arrivals199.setdefault(seat, [])
        if covered:
            self.transitions.pop(seat,None)
            self._reads.pop(seat,None)
            if previous and (occupied is False or match is not True):
                self._held.add(seat)
            return
        if occupied is False:
            self._reads.pop(seat,None)
            if previous is False:
                self._held.discard(seat)
                self.transitions.pop(seat,None)
                return
            if kind=="empty":
                self._settle(seat,False,None,None)
            else:
                self._held.add(seat)
                self.transitions[seat]="empty",None,None,now,now
            return
        # A residual portrait or name alone cannot refill a confirmed vacancy.
        if occupied is not True and (previous is False or not (raw or signature)):
            self.transitions.pop(seat,None)
            if previous:
                self._held.add(seat)
                self._reads.pop(seat,None)
            return
        if previous is None:
            self.occupants[seat]=True
            self.anchors[seat]=self._read_name(seat,raw,signature),signature
            if ink:
                self._name_ink[seat]=ink
            self._held.discard(seat)
            self.transitions.pop(seat,None)
            return

        mismatch=bool(raw and identified and not self._same_name(seat,old,raw))
        # Some sources provide reliable name templates but no portraits. Only
        # accept two unsolicited, identical exact matches on such sources.
        # Neither an OCR guess nor a conflicting name can undo a correction.
        name_only=(not self.panel_names and mismatch and not (anchor or signature) and seat not in self.corrections
                   and raw in self.directory.labels and self.frame.fields[prefix+"name"].confidence>=.84
                   and self.frame.fields[prefix+"name"].reason in ("template","centered_nickname_template"))
        if match is False and previous:
            # Text image comparison only vetoes replacement. It cannot
            # restore an identity, trigger OCR or resolve an alias.
            if (occupied is not True or avatar_match(self._name_ink.get(seat),ink) is True
                    or _same_flank(anchor,signature)):
                self._held.add(seat)
                self.transitions.pop(seat,None)
                return
        if previous is False or match is False or name_only:
            change="seated" if previous is False else "named" if name_only else "replaced"
            stable_face=avatar_match(last_signature,signature)
            stable_name=bool(raw and raw==last_raw)
            if kind!=change or stable_face is not True or not 0<now-last<=1_500_000_000:
                since=now
            # A real H5 signature is a small side crop of the portrait.
            # Require it to stay unlike the anchor across a clean interval;
            # consecutive frames of a short animation are not independent.
            replaced=(stable_face is True and match is False and
                      (self.frame.fields[prefix+"avatar_signature"].reason!="avatar_side_texture"
                       or now-since>=6_000_000_000))
            confirmed=(kind==change and stable_face is not False and
                       (replaced or (name_only and stable_name) or change=="seated"))
            if self.panel_names and change=="seated":
                confirmed = kind==change and 0<now-last<=1_500_000_000
            if confirmed:
                name=(last_raw or raw) if self.panel_names else (raw if stable_name else None)
                self._settle(seat,True,name,signature)
                if ink:
                    self._name_ink[seat]=ink
                if raw and not name:
                    self._reads[seat]=raw,signature
            else:
                self._held.add(seat)
                self.transitions[seat]=change,raw,signature,since,now
            return
        self.transitions.pop(seat,None)
        if mismatch or (identified and anchor and match is not True and not raw):
            self._held.add(seat)
            return
        # A manual caption entered through an occlusion is not a portrait
        # or a name observation. Keep it out of profiles until evidence returns.
        if seat in self.corrections and not (old or anchor or raw or signature):
            self._held.add(seat)
            return
        if seat in self._held:
            self._held.discard(seat)
            self._retry.pop(seat,None)
        if not identified:
            old=self._read_name(seat,raw,signature)
        if ink:
            self._name_ink.setdefault(seat,ink)
        self.anchors[seat]=old,anchor or signature

    def _identity_token(self,seat):
        if self.panel_names:
            # The desktop invalidates a seat only when occupation changes.
            # Names and portrait overlays have their own display lifetime.
            return self.occupant_generation[seat]
        if seat not in self._held:
            corrections=self.corrections.get(seat)
            return corrections[-1] if corrections else self.anchors.get(seat,(None,None))[0]

    def update_locked_seats(self,surface):
        token=(self.frame.source_id,self.frame.frame_id,self.frame.capture_ns)
        if token==self._last_frame:
            return
        self._last_frame=token
        self._tick+=1
        self.rescan_seats.clear()
        for seat in range(1,10):
            before=self._identity_token(seat)
            self._locked_seat(seat)
            if self._identity_token(seat)!=before:
                self.changed_seats.add(seat)

    def update(self, observation):
        self.frame = observation
        self.room_changed=False
        self.changed_seats.clear()
        if self.playback:
            self.update_playback()
            return
        surface = observation.fields.get("surface")
        if observation.status != "ok" or (surface and surface.value == "lobby"):
            self.room = None
            self.corrections.clear()
            self.anchors.clear()
            return
        table = self.value("table_id")
        if not table:
            self.anchors.clear()
            return
        room = observation.source_id, table, observation.calibration_id
        if self.room != room:
            self.corrections.clear()
        self.room = room
        self.anchors.clear()
        for seat in range(1, 10):
            prefix = f"seat.{seat}."
            raw = self.value(prefix+"name")
            signature = self.value(prefix+"avatar_signature")
            if self.value(prefix+"occupied") is False:
                self.corrections.pop(seat, None)
                continue
            if raw or signature:
                self.anchors[seat] = raw, signature
            if seat not in self.corrections:
                continue
            recent = self.corrections[seat][-1]
            same = avatar_match(recent.signature, signature)
            if same is False or (same is None and raw and recent.raw and raw != recent.raw):
                self.corrections.pop(seat)

    def value(self, field):
        item = self.frame.fields.get(field) if self.frame else None
        return item.value if (item and item.confidence >= CONFIDENCE and "conflict" not in (item.reason or "")
                              and item.reason!="duplicate_nickname_match") else None

    def can_correct198(self, seat):
        """Local caption edits are independent of current decision evidence."""
        if not (type(seat) is int and 1 <= seat <= 9 and self.lock_until_restart
                and self.playback and self.playback_snapshot and self.room and self.frame
                and self.frame.status == "ok"
                and (self.value("surface") == "table" or self.value("table_id") is not None)):
            return False
        occupied = self.value(f"seat.{seat}.occupied")
        previous = self.occupants.get(seat)
        return occupied is True or (occupied is not False and previous is True)

    def edit_token198(self, seat, active=None):
        if not self.can_correct198(seat) or (active is not None and not active(seat)):
            return None
        return SeatEdit198(self, seat, self.room, self._edit_generation199[seat], active)

    def valid_edit198(self, seat, token):
        return (isinstance(token, SeatEdit198) and token.owner is self and token.seat == seat
                and self.can_correct198(seat) and self.room == token.room
                # Do not let the correction itself cancel a name-only swap.
                # Portrait transitions remain quarantined until confirmed.
                and self.transitions.get(seat, (None,))[0] != "named"
                and self._edit_generation199[seat] == token.generation
                and (token.active is None or token.active(seat)))

    def change(self, seat, player=None, *, new_name=None, token198=None):
        if token198 is not None:
            if not self.valid_edit198(seat, token198):
                raise ValueError("座位或牌桌已变化，请重新打开纠正。")
        elif not self.can_edit(seat):
            raise ValueError("座位、房间或玩家画面待确认。")
        raw, signature = self.anchors.get(seat, (None, None))
        if player is None:
            name = (new_name or "").strip()
            if not self.directory.path or not name or any(key(name) == key(label) for label in self.directory.labels):
                raise ValueError("请输入已确认且数据库中没有的昵称。")
        else:
            name = self.directory.players[player][0]
        if token198 is not None and seat in self._arrivals199:
            self._arrivals199[seat].append(Correction(player, name, None, None))
            return
        if token198 is not None and not (raw or signature):
            # A covered first frame can prove occupation without proving identity.
            self.occupants[seat] = True
            self._held.add(seat)
        self.corrections.setdefault(seat, []).append(Correction(player, name, signature, raw))
        self._seat_rows.pop(seat,None)
        self._reads.pop(seat,None)
        self._retry.pop(seat,None)
        self.rescan_seats.discard(seat)

    def undo(self, seat, *, token198=None):
        if token198 is not None and not self.valid_edit198(seat, token198):
            raise ValueError("座位或牌桌已变化，请重新打开纠正。")
        if token198 is not None and seat in self._arrivals199:
            if self._arrivals199[seat]:
                self._arrivals199[seat].pop()
            return
        if seat in self.corrections:
            self.corrections[seat].pop()
            self._seat_rows.pop(seat,None)
            if not self.corrections[seat]:
                del self.corrections[seat]

    def can_edit(self, seat):
        if self.playback:
            return (self.playback_snapshot and seat not in self._held and seat in self.anchors and self.occupants.get(seat) is True
                    and self.frame.status == "ok" and
                    (self.value("surface") == "table" or self.value("table_id") is not None))
        return seat in self.anchors and self.value("table_id") is not None

    def panel_rows216(self):
        """Return the identities behind the visible captions, never the OCR candidates.

        Seat numbers stay distinct even when the exact same label is displayed.
        rows() remains separate for evidence capture and verified recording.
        """
        if not (self.panel_names and self.playback and self.lock_until_restart):
            return self.rows()
        if not self.playback_snapshot:
            return (SeatIdentity(),)*9
        return self._captions260()

    def _captions260(self):
        """Presentation only. Decision and recording callers must check the snapshot."""
        rows = list(self._roster(panel=True))
        for seat, pending in self._arrivals199.items():
            if pending:
                item = pending[-1]
                hands = self.directory.players[item.player][1] if item.player is not None else 0
                rows[seat-1] = SeatIdentity(status="known" if item.player else "new",
                                            player=item.player, name=item.name, hands=hands, manual=True)
            elif (self.value(f"seat.{seat}.stack") == 0
                  or getattr(self.frame.fields.get(f"seat.{seat}.occupied"), "reason", None) == "stack_visible"
                  or self._covered(seat, self.value(f"seat.{seat}.name"))):
                rows[seat-1] = SeatIdentity()
        return tuple(rows)

    def display_labels(self):
        """Persistent desktop captions. Never parse formatted text for IDs."""
        if (self.panel_names and self.playback and self.lock_until_restart
                and self.room and not self.playback_snapshot):
            return tuple(row.display for row in self._captions260())
        if not (self.playback and self.lock_until_restart and self.playback_snapshot):
            return ()
        if self.panel_names:
            return tuple(row.display for row in self.panel_rows216())
        labels = [item.display for item in self._roster()]
        for seat, pending in self._arrivals199.items():
            if pending:
                item = pending[-1]
                hands = self.directory.players[item.player][1] if item.player is not None else 0
                labels[seat-1] = SeatIdentity(name=item.name, hands=hands).display
            elif (self.value(f"seat.{seat}.stack") == 0
                  or getattr(self.frame.fields.get(f"seat.{seat}.occupied"), "reason", None) == "stack_visible"
                  or self._covered(seat, self.value(f"seat.{seat}.name"))):
                labels[seat-1] = "待确认"
        return tuple(labels)

    def rows(self):
        if not (self.playback and self.lock_until_restart):
            return self._roster()
        if not (self.playback_snapshot and self.frame.status=="ok" and
                (self.value("surface")=="table" or self.value("table_id") is not None)):
            return (SeatIdentity(),)*9
        # Check duplicates before masking the held seats. Otherwise an
        # unresolved duplicate could acquire a profile during an occlusion.
        return tuple(SeatIdentity() if seat in self._held else item
                     for seat,item in enumerate(self._roster(),1))

    def _roster(self, *, panel=False):
        identities = []
        locked=self.playback and self.lock_until_restart
        for seat in range(1, 10):
            if locked and seat in self._seat_rows:
                identities.append(self._seat_rows[seat])
                continue
            prefix = f"seat.{seat}."
            raw = self.anchors.get(seat, (None, None))[0] if self.playback else self.value(prefix+"name")
            empty = self.occupants.get(seat) is False if self.playback else self.value(prefix+"occupied") is False
            if empty:
                identities.append(SeatIdentity(status="empty"))
                continue
            current = self.corrections.get(seat, ())
            if current:
                match = current[-1]
                anchor = self.anchors.get(seat)
                if self.playback or anchor and (avatar_match(match.signature, anchor[1]) is True or
                               bool(match.raw and match.raw == anchor[0]) or match.signature == anchor[1]
                               and match.signature is not None):
                    hands = self.directory.players[match.player][1] if match.player is not None else 0
                    identities.append(SeatIdentity(raw, "known" if match.player else "new", match.player,
                                                   match.name, hands, manual=True))
                else:
                    identities.append(SeatIdentity(raw))
                if locked:
                    self._seat_rows[seat]=identities[-1]
                continue
            player = self.directory.labels.get(raw)
            if player is not None:
                name, hands = self.directory.players[player]
                identities.append(SeatIdentity(raw, "known", player, name, hands))
            else:
                candidates = self.directory.search(raw) if raw else ()
                if self.playback and raw and not (locked and candidates):
                    identities.append(SeatIdentity(raw, "new_read", name=raw, hands=0, candidates=candidates))
                else:
                    identities.append(SeatIdentity(raw, candidates=candidates))
            if locked and raw:
                self._seat_rows[seat]=identities[-1]
        if panel:
            return tuple(identities)
        counts = Counter(identity.player for identity in identities if identity.player is not None)
        manual = Counter(item.player for item in identities if item.manual and item.player is not None)
        return tuple(SeatIdentity(item.raw, status="conflict", manual=item.manual)
                     if counts[item.player] > 1 and not (item.manual and manual[item.player] == 1)
                     else item for item in identities)
