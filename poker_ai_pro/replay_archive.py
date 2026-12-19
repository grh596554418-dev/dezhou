"""Persist a conservative replay audit in an isolated copy of the history schema."""

from collections import Counter
from contextlib import closing
from dataclasses import asdict
import json

from .audit import hash_file
from .archive93 import Proof
from . import receipt181
from .seat_rules import blind_seats
from .history.projection import opportunities, store_opportunities
from .history.reviewed import verified_actions as verified_observed_actions
from .history.store import audit_event, connect, digest, ensure_player, json_text, resolve, transaction, utc_now
from .replay_actions import action_frames, compare_route, observed_route
from .replay_settlement import settlement_candidates, visible_receipt


def opening_balance160(window, hand, credit):
    """Cross-check an already proved credit. Never infer a receipt from this check."""
    rows = window["observations"]
    if not credit or len(rows) < 2 or window.get("external_motion160"):
        return None
    if any("occlusion_start" in r for r in rows):
        return None
    seat = hand["winner"]
    dealt = set(range(1, 10)).difference(hand["undealt"])
    sb, bb = blind_seats(hand["button"], dealt)
    posts = [0] * 9
    posts[sb-1], posts[bb-1] = hand["blinds"]
    pot = sum(posts) + len(dealt)*hand["ante"]
    start = window["start"]
    opening = rows[0]["stack_candidates"][seat-1]
    if type(opening) is not int or opening <= 0:
        return None
    for frame, row in enumerate(rows[:2], start):
        if (row["frame"] != frame or row["street"] != "preflop" or row["board"]
                or not row["action_labels"] or any(row["action_labels"])
                or row["pot"] != pot or row["pot_display_candidate"] != pot
                or list(row["contributions"] or ()) != posts
                or row["stack_candidates"][seat-1] != opening):
            return None
    expected = opening + hand["ante"] + posts[seat-1] + hand["net"]
    return dict(seat=seat, opening_frames=[start, start+1], opening=opening,
                expected=expected, observed=credit["after"], matched=expected == credit["after"])


def matching_terminal(conn, source_hash, room, dealer, board, start, frames):
    """Match overlapping hand windows with intersecting or adjacent banner frames."""
    if len(frames) != 2:
        return None
    matches = conn.execute(
        """SELECT h.id,h.review_status FROM hands h JOIN sources s ON h.source_id=s.id
           WHERE s.sha256=? AND h.legacy_source='offline_replay'
             AND h.table_key=? AND h.button_seat=? AND h.board_raw=?
             AND json_type(h.raw_json,'$.terminal_frames')='array'
             AND json_array_length(h.raw_json,'$.terminal_frames')=2
             AND json_extract(h.raw_json,'$.start') < ?
             AND json_extract(h.raw_json,'$.terminal_frames[0]') > ?
             AND json_extract(h.raw_json,'$.terminal_frames[0]') <= ?
             AND json_extract(h.raw_json,'$.terminal_frames[1]') >= ?
           LIMIT 2""", (source_hash, room, dealer, board, frames[0], start,
                        frames[1]+1, frames[0]-1)).fetchall()
    return matches[0] if len(matches) == 1 else None


def matching_partial(conn, source_hash, room, dealer, board, start, end, frames):
    if start >= end:
        return None
    records = conn.execute("""SELECT h.id,h.review_status,h.board_raw FROM hands h
        JOIN sources s ON s.id=h.source_id WHERE s.sha256=? AND h.legacy_source='offline_replay'
        AND h.table_key=? AND h.button_seat=?
        AND json_extract(h.raw_json,'$.start') < ? AND json_extract(h.raw_json,'$.end_frame') > ?
        AND (?=0 OR json_array_length(h.raw_json,'$.terminal_frames')=0)""",
        (source_hash, room, dealer, end, start, len(frames))).fetchall()
    cards = tuple(board.split(",")) if board else ()
    matches = []
    for row in records:
        earlier = tuple(row["board_raw"].split(",")) if row["board_raw"] else ()
        shared = min(len(cards), len(earlier))
        if cards[:shared] == earlier[:shared]:
            matches.append(row)
    if len(matches) > 1:
        raise ValueError("Ambiguous overlap between saved replay windows.")
    return matches[0] if matches else None


class ReplayArchive:
    def __init__(self, db, source, review=None, review_sha256=None, identity_db=None):
        self.db = db.resolve()
        self.source = source.resolve()
        self.sha256 = hash_file(self.source)
        self.review = None
        self.review_manifest_hash = None
        self.canonical_names = {}
        self._history262 = identity_db
        self._roster_cache262 = {}
        if identity_db:
            if identity_db.resolve() == self.db:
                raise ValueError("Identity source must be separate from the scratch archive.")
            with closing(connect(identity_db, read_only=True)) as reference:
                self.canonical_names = dict(reference.execute(
                    "SELECT canonical_name,canonical_name FROM players WHERE platform='wepoker'"))
                self.canonical_names.update(reference.execute("""
                    SELECT a.observed_name,p.canonical_name FROM aliases a JOIN players p ON p.id=a.player_id
                    WHERE a.platform='wepoker'"""))
        if review:
            if review_sha256 != self.sha256:
                raise ValueError("Reviewed manifest must be bound to the decoded video's SHA-256.")
            payload = json.loads(review.read_text(encoding="utf-8"))
            if payload.get("video_sha256", self.sha256) != self.sha256:
                raise ValueError("Reviewed manifest identifies a different video.")
            if payload["session"] != self.source.parent.name:
                raise ValueError("Reviewed manifest session does not match the source.")
            self.review = payload
            self.review_manifest_hash = hash_file(review)
        self.events = []
        self._proof93 = None
        with transaction(self.db) as conn:
            marker = conn.execute("SELECT name FROM sqlite_master WHERE name='replay_archive_meta'").fetchone()
            if not marker and conn.execute("SELECT 1 FROM sources LIMIT 1").fetchone():
                raise ValueError("Select an empty scratch history or one created by replay archive.")
            conn.execute("CREATE TABLE IF NOT EXISTS replay_archive_meta (id INTEGER PRIMARY KEY CHECK(id=1))")
            conn.execute("INSERT OR IGNORE INTO replay_archive_meta VALUES(1)")
        self.active = None
        self.watching_banner = None
        self.finished_banner = False
        self.last_finished_hand = None
        self.receipt_candidates = []
        self.last_receipt = None
        self.last_read_ns = None
        self.last_read_source = None
        self.last_read_frame = None
        self.identity_obscured = False
        self.tail181 = None
        self.external_watch = None

    @staticmethod
    def value(observation, key):
        field = observation.fields.get(key)
        return field.value if field and field.confidence >= .78 else None

    def capture_transfers(self, index, observation):
        watch = self.external_watch
        table = (self.value(observation, "table_id"), self.value(observation, "dealer"))
        if (watch["source"] != observation.source_id or observation.status == "lobby"
                or observation.capture_ns-watch["start_ns"] > 10_000_000_000
                or any(now is not None and now != old for now, old in zip(table, watch["table"]))):
            self.external_watch = None
            return
        if self.value(observation, "hand.squid_settlement_animation"):
            watch["animation"] = index
        amounts = self.value(observation, "hand.external_transfers")
        if (not amounts or watch["animation"] is None or table != watch["table"]
                or self.value(observation, "hand.settlement_banner") is not True):
            watch["signed"] = None
            return
        if watch["signed"] is None or watch["signed"][1] != amounts:
            watch["signed"] = index, amounts
            return
        if index <= watch["signed"][0]:
            return
        frames = [watch["animation"], watch["signed"][0], index]
        with transaction(self.db) as conn:
            record = conn.execute("SELECT * FROM hands WHERE id=?", (watch["hand_id"],)).fetchone()
            raw = json.loads(record["raw_json"])
            account = dict(kind="squid", amounts_by_seat=list(amounts), evidence_frames=frames)
            prior = raw.get("external_settlement")
            if prior is None:
                raw["external_settlement"] = account
                raw["evidence_frames"] = sorted(set(raw["evidence_frames"]) | set(frames))
                conn.execute("UPDATE hands SET raw_json=?,content_hash=? WHERE id=?",
                             (json_text(raw), digest(raw), record["id"]))
            elif prior["amounts_by_seat"] != list(amounts):
                audit_event(conn, "external_settlement_conflict", account, source_id=record["source_id"],
                            hand_id=record["id"], external_key=record["external_key"])
        self.external_watch = None

    def capture(self, index, observation, state, *, identities=None):
        if self.external_watch:
            self.capture_transfers(index, observation)
        marker = self.value(observation, "hand.settlement_banner")
        room = self.value(observation, "table_id")
        dealer = self.value(observation, "dealer")
        table = (room, dealer)
        if self.tail181:
            receipt181.observe_pending(self,index,observation,table)
        if self.active and (self.value(observation, "hand.squid_settlement_animation")
                            or self.value(observation, "hand.external_transfers")):
            self.active["external_motion160"] = True
        if self.active and self.active["terminal_frames"]:
            first = self.active["terminal_frames"][0]
            if (table == self.active["table"] and observation.status == "ok"
                    and index <= first+40):
                if marker is True:
                    self.active["terminal_frames"][1] = index
                    if self._proof93 and self._proof93.route:
                        self._proof93.terminal(index, observation)
                        if self._proof93.reason:
                            self.last_receipt = None
                            return
                    self.capture_receipt(index, observation)
                return
            self.save(first, None)
        if self.active and (observation.status == "lobby" or
                            room is not None and room != self.active["table"][0] or
                            all(table) and table != self.active["table"]):
            self.save(index, "table_or_hand_changed_before_terminal")
        if marker is True:
            if self.active and table == self.active["table"] and not self.finished_banner:
                if (identities is not None and str(observation.frame_id).startswith("live:")
                        and str(observation.source_id).lower().endswith(".mp4")
                        and self.value(observation, "layout.table_variant") == "compact"):
                    self.active["require_identity160"] = True
                if self._proof93:
                    self._proof93.terminal(index, observation)
                if self.watching_banner is None:
                    self.watching_banner = index
                elif index > self.watching_banner:
                    self.active["terminal_frames"] = [self.watching_banner, index]
                    route = observed_route(self.active["observations"], dealer)
                    self.receipt_candidates = settlement_candidates(self.active, route)
                    # A second proof can repair ambiguous action order. It never
                    # overrides the existing complete route or reviewed evidence.
                    if not self.receipt_candidates and self._proof93 and not self.review:
                        repaired = self._proof93.resolve()
                        if repaired:
                            checked = {**self.active, "observations": self._proof93.rows}
                            self.receipt_candidates = settlement_candidates(checked, repaired)
                    if self.receipt_candidates:
                        self.capture_receipt(index, observation)
                    else:
                        pending = self.active
                        self.save(self.watching_banner, None)
                        receipt181.watch(self,index,observation,pending)
            return
        self.finished_banner = False
        self.watching_banner = None
        if not all(table) or state.table_id != room or state.hand_id is None:
            if state.status in ("table_layout_unconfirmed", "table_unconfirmed"):
                self.identity_obscured = bool(self.active and dealer == self.active["table"][1]
                                              and room in (None, self.active["table"][0]))
            elif state.status != "awaiting_confirmation":
                self.identity_obscured = False
            return
        if (table, state.hand_id) == self.last_finished_hand:
            return
        occlusion_start = None
        if self.active and self.active["hand"] != state.hand_id:
            if self.same_decision(observation, state) or self.continued_round(observation, state):
                occlusion_start = self.last_read_frame
                self.active["hand"] = state.hand_id
            elif state.street != "preflop":
                return
            else:
                self.save(index, "new_hand_before_terminal")
        self.last_read_ns = observation.capture_ns
        self.last_read_source = observation.source_id
        self.last_read_frame = index
        self.identity_obscured = False
        if not self.active:
            self._proof93 = Proof(observation.source_id, state.hand_id, table)
            self.active = {"table": table, "hand": state.hand_id, "start": index,
                           "observations": [], "street_order": [], "terminal_frames": [],
                           "wager_evidence": [], "seat_names": {}, "seen_seats": [], "classic_squid": False}
        if self._proof93:
            self._proof93.observe(index, observation, state)
        self.active["classic_squid"] |= any(
            key.startswith("squid.seat.") and field.confidence >= .78 and field.value == "present"
            for key, field in observation.fields.items())
        self.active["wager_evidence"] = [asdict(item) for item in state.wager_evidence]
        if identities is None:
            names_for_frame = state.names or ()
        else:
            names_for_frame = tuple(identity.name or identity.raw for identity in identities)
            self.correct_names(index, state.hand_id, identities)
        for seat, name in enumerate(names_for_frame, 1):
            if name:
                names = self.active["seat_names"].setdefault(seat, {})
                names.setdefault(name, index)
        seen = {seat for seat, occupied in enumerate(state.seats or (), 1) if occupied}
        seen.update(item.seat for item in state.wager_evidence)
        self.active["seen_seats"] = sorted(seen.union(self.active["seen_seats"]))
        row = {"street": state.street, "board": state.visible_cards,
               "pot": state.pot, "pot_display_candidate": self.value(observation, "pot.total"),
               "contributions": state.contributions, "hero_to_act": state.hero_to_act,
               "action_labels": self.value(observation, "hand.action_labels"),
               "showdown_seats": self.value(observation, "hand.showdown_seats"),
               "stack_candidates": tuple(self.value(observation, f"seat.{seat}.stack_candidate")
                                         for seat in range(1, 10)),
               "departed_contributions": [asdict(item) for item in state.absent_contributions]}
        recovered_here = {item.seat: item.basis for item in state.wager_evidence
                          if item.frame == observation.frame_id and item.basis == "reconciled_stack_and_pot"}
        if recovered_here:
            row["recovered_wagers"] = recovered_here
        rows = self.active["observations"]
        if occlusion_start is not None:
            row["occlusion_start"] = occlusion_start
        if not rows or any(rows[-1].get(key) != value for key, value in row.items()):
            rows.append({"frame": index, **row})
        if not self.active["street_order"] or self.active["street_order"][-1] != state.street:
            self.active["street_order"].append(state.street)

    def correct_names(self, index, hand_id, identities):
        if not self.active or self.active["hand"] != hand_id:
            return
        for seat, identity in enumerate(identities, 1):
            if not identity.manual or not identity.name:
                continue
            if identity.manual is True:
                old = self.active.get("manual160",{}).get(seat)
                if old and (self.canonical_names.get(old["name"],old["name"]) !=
                            self.canonical_names.get(identity.name,identity.name)):
                    self.active.setdefault("manual_conflicts262",{})[seat] = old
                self.active.setdefault("manual160", {})[seat] = dict(name=identity.name, frame=index)
            names = self.active["seat_names"].get(seat, {})
            if set(names) == {identity.name}:
                continue
            audit = self.active.setdefault("seat_name_corrections", [])
            audit.append({"seat": seat, "frame": index, "previous": names, "name": identity.name})
            self.active["seat_names"][seat] = {identity.name: index}

    def finish(self):
        if self.active and self.active["observations"]:
            frames = self.active["terminal_frames"]
            if frames:
                self.save(frames[0], None)
            else:
                self.save(self.active["observations"][-1]["frame"], "end_of_video_without_settlement")

    def same_decision(self, observation, state):
        """A flying card can briefly obscure the table ID between two identical decisions."""
        previous = self.active["observations"][-1]
        labels = self.value(observation, "hand.action_labels")
        return (self.identity_obscured and self.last_read_source == observation.source_id
                and 0 < observation.capture_ns - self.last_read_ns <= 600_000_000
                and previous["street"] == state.street and previous["board"] == state.visible_cards
                and (state.street == "preflop" or (state.contributions is not None
                     and state.contributions == previous["contributions"] and any(state.contributions)))
                and labels and labels == previous["action_labels"]
                and ((labels.count("fold") >= 2 and any(k in labels for k in ("raise", "call", "bet")))
                     or (labels.count("fold") >= 1 and state.contributions is not None
                         and state.contributions == previous["contributions"] and any(state.contributions)))
                and previous["pot_display_candidate"] is not None
                and self.value(observation, "pot.total") == previous["pot_display_candidate"])

    def continued_round(self, observation, state):
        """Reconnect only a balanced street collection or a uniquely matched outstanding wager."""
        if (self.last_read_source != observation.source_id or self.last_read_ns is None
                or not 0 < observation.capture_ns-self.last_read_ns <= 3_000_000_000):
            return False
        rows = self.active["observations"]
        old = next((r for r in reversed(rows) if r["contributions"] is not None), None)
        labels = self.value(observation, "hand.action_labels")
        if not old or not labels or state.contributions is None or old["street"] != rows[-1]["street"]:
            return False
        before, current = old["contributions"], state.contributions
        old_labels = old["action_labels"]
        if not old_labels or old_labels.count("fold") < 2 or any(
                a == "fold" and b != "fold" for a, b in zip(old_labels, labels)):
            return False
        if state.street == "flop" and old["street"] == "preflop":
            return (not any(current) and state.pot == old["pot"] and max(before) > 0
                    and all(v == max(before) for v, label in zip(before, old_labels) if label != "fold")
                    and all((a == "fold") == (b == "fold") for a, b in zip(old_labels, labels)))
        if state.street != "preflop" or old["street"] != "preflop" or max(before) <= 0:
            return False
        changes = [i for i, (a, b) in enumerate(zip(before, current)) if a != b]
        if len(changes) != 1:
            return False
        i = changes[0]
        return (labels[i] == "call" and current[i] == max(before) and current[i] > before[i]
                and state.pot-old["pot"] == current[i]-before[i]
                and all(a == b or (j == i and b == "call") or b == "fold"
                        for j, (a, b) in enumerate(zip(old_labels, labels))))

    def capture_receipt(self, index, observation):
        window = self.active
        nets = self.value(observation, "hand.winner_nets")
        stacks = [self.value(observation, f"seat.{seat}.stack_candidate") for seat in range(1, 10)]
        checked = window
        if self._proof93 and self._proof93.route:
            if self._proof93.reason:
                return
            checked = {**window, "observations": self._proof93.rows}
        hand, credit = visible_receipt(checked, self.receipt_candidates, index, nets, stacks)
        if hand is None:
            self.last_receipt = None
            receipt181.resolve(self,observation,index,stacks)
            return
        window.pop("_receipt181",None)
        seat = hand["winner"]
        signature = (seat, credit["after"] if credit else None, nets[seat-1] if nets else None)
        previous = self.last_receipt
        if previous and previous[0] == signature and index > previous[1]:
            balance = opening_balance160(window, hand, credit)
            if balance:
                window["balance160"] = balance
                if not balance["matched"]:
                    self.save(window["terminal_frames"][0], "winner_balance_unreconciled160")
                    return
            window["receipt_frames"] = [previous[1], index]
            if credit:
                window["observed_winner_credit"] = credit
            if nets and nets[seat-1] is not None:
                window["observed_winner_net"] = {"seat": seat, "net": nets[seat-1], "frame": index}
            self.save(window["terminal_frames"][0], None, derived=hand)
            if self.events[-1]["result"] != "review_conflict":
                self.external_watch = dict(hand_id=self.events[-1]["id"], table=window["table"],
                                           source=observation.source_id, start_ns=observation.capture_ns,
                                           animation=None, signed=None)
        elif previous is None or index >= previous[1]:
            self.last_receipt = signature, index

    def reviewed_match(self, window, end, *, supplement=False):
        if not self.review or (not window["terminal_frames"] and not supplement):
            return None
        room, dealer = window["table"]
        if room != self.review["table"] or not window["street_order"]:
            return None
        if window["street_order"][0] != "preflop":
            return None
        matches = []
        for hand in self.review["hands"]:
            frames = hand["frames"]
            settlement = hand.get("settlement_start_frame", frames[-1])
            board = tuple(hand["board"])
            stages = ["preflop", "flop", "turn", "river"][:len(hand["streets"])]
            terminal_matches = abs(end-settlement) <= 25 or (
                supplement and not window["terminal_frames"] and frames[0] < end <= settlement)
            if (dealer == hand["button"] and abs(window["start"]-frames[0]) <= 20 and terminal_matches
                    and window["street_order"] == stages
                    and any(tuple(r["board"] or ()) == board and r["pot"] == hand["pot"]
                            for r in window["observations"])):
                matches.append(hand)
        return matches[0] if len(matches) == 1 else None

    def receipt_matches_review(self, window, end, derived):
        if not self.review or self.review["table"] != window["table"][0]:
            return False
        fields = ("button", "board", "streets", "winner", "pot", "refund", "payout", "net")
        matches = []
        for hand in self.review["hands"]:
            terminal = hand.get("settlement_start_frame", hand["frames"][-1])
            first, last = hand.get("settlement_banner_frames", (terminal-25, terminal+25))
            if (abs(window["start"]-hand["frames"][0]) <= 20 and first-3 <= end <= last+3
                    and all(hand[key] == derived[key] for key in fields)
                    and set(hand.get("undealt", ())) == set(derived.get("undealt", ()))):
                matches.append(hand)
        return len(matches) == 1

    def save(self, end, interruption, *, derived=None):
        window = self.active
        room, dealer = window["table"]
        window.pop("_receipt181",None)
        evidence = derived or (self.reviewed_match(window, end) if not interruption else None)
        receipt_missing = bool(self.receipt_candidates and derived is None)
        self.receipt_candidates = []
        self.last_receipt = None
        if window["terminal_frames"]:
            self.last_finished_hand = (window["table"], window["hand"])
            self.finished_banner = True
        route = observed_route(window["observations"], dealer)
        proof = self._proof93
        if proof and proof.first_failure is not None and not evidence:
            window["first_failure160"] = dict(frame=proof.first_failure, reason=proof.reason)
        if proof and not self.review and not interruption:
            if proof.route and not proof.reason:
                route = proof.route
                window["proof93"] = dict(proof.audit, clock=proof.clock, rows=proof.rows)
            elif proof.reason and not evidence:
                window["proof93"] = dict(status="blocked", reason=proof.reason)
        if derived and self.receipt_matches_review(window, end, derived):
            window["receipt_review_confirmed"] = True
        confirmed_review = evidence is not None and (not derived or window.get("receipt_review_confirmed"))
        mode = (self.review.get("mode") if confirmed_review else
                "classic_squid" if derived and window["classic_squid"] else None)
        if derived and not confirmed_review and getattr(self,"declared_standard142",False):
            if not window["classic_squid"]:
                mode="standard"
                window["game_basis142"]="explicit_panel_standard"
        actions, refunds = (), ()
        invalid_review = None
        if evidence:
            from import_232726_reviewed import verified_actions
            try:
                actions, refunds = (verified_observed_actions if derived else verified_actions)(evidence)
                if derived and window.get("proof93", {}).get("status") == "resolved":
                    for event, action in zip(route["actions"], actions, strict=True):
                        if (event["seat"], event["street"], event["kind"], event["amount"]) != (
                                action["player"], action["street"], action["kind"], action["raw_amount"]):
                            raise ValueError("Repaired action does not match the settled route.")
                        if ("+rapid87_" in event["basis"] or event["basis"].startswith("collection_")
                                or "+bridge180" in event["basis"]):
                            action["provenance"] = "inferred"
                if not derived and route["actions"]:
                    route["comparison"] = compare_route(route, actions)
                    if (route["comparison"] == "conflict" and not route["unordered_frames"]
                            and len(route["actions"]) == len(actions)
                            and all(action["amount"] is not None for action in route["actions"])):
                        raise ValueError("Observed action route conflicts with reviewed actions.")
                names = self.evidence_names(window, evidence, derived)
                if derived and set(names).intersection(window.get("manual_conflicts262",{})):
                    raise ValueError("手内人工核名冲突")
                if derived and window.get("require_identity160"):
                    unknown = self.unconfirmed160(window, evidence, names)
                    if (any(names.get(seat) not in self.canonical_names for seat in unknown)
                            and not confirmed_review and self._history262):
                        from .offline_review import archive82, roster262
                        manifest = archive82.state_path(self.source)
                        if manifest.is_file() and window.get("capture93"):
                            state = json.loads(manifest.read_text("utf8"))
                            if (state["video_sha256"] != self.sha256 or
                                    state["frames_sha256"] != window["capture93"]["frames_sha256"]):
                                raise ValueError("录像或身份时间轴已改变")
                            seats = set(range(1,10))-set(evidence.get("undealt", ()))
                            interval = dict(start=window["start"],end=window["terminal_frames"][0]-1)
                            roster = roster262.resolve_hand(self.source,state,interval,self._history262,
                                                            seats,cache=self._roster_cache262)
                            window["roster262"] = roster
                            unknown = roster["missing"]
                            names = self.evidence_names(window,evidence,derived)
                    if unknown:
                        window["unconfirmed_seats160"] = unknown
                        raise ValueError("unconfirmed_recorded_identity160")
                self.check_roster(evidence, names, mode)
                if derived and confirmed_review:
                    if any(self.canonical_names.get(observed, observed) != self.canonical_names.get(names[seat], names[seat])
                           for seat, values in window["seat_names"].items() if seat in names for observed in values):
                        raise ValueError("Observed names conflict with the source-bound roster.")
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                if not derived:
                    evidence = None
                    actions, refunds = (), ()
                    mode = None
                invalid_review = str(exc)
        verified = evidence is not None and invalid_review is None
        status = "verified" if verified else "pending"
        reasons = []
        if not verified:
            if interruption:
                reasons.append(interruption)
            elif derived:
                reasons.append("settlement_verified_identity_or_game_pending")
            elif receipt_missing:
                reasons.append("winner_credit_or_net_unconfirmed")
            else:
                reasons.append("settlement_caption_without_verified_winner_or_payout")
            if window["street_order"][0] != "preflop":
                reasons.append("opening_missing")
            if any(row["contributions"] is None for row in window["observations"]):
                reasons.append("wagers_unconfirmed_on_some_frames")
            if window.get("unconfirmed_seats160"):
                reasons.append("unconfirmed_recorded_identity160")
            if invalid_review is not None:
                reasons.append("invalid_completion: "+invalid_review)
        key = f"offline-replay:{self.sha256}:{room}:{dealer}:{end}"
        raw = {**window, "end_frame": end, "video": str(self.source), "sha256": self.sha256,
               "evidence_frames": sorted({window["start"], end, *window["terminal_frames"],
                                          *window.get("receipt_frames", ()), *action_frames(route),
                                          *(m["frame"] for m in window.get("manual160", {}).values()),
                                          *(i for note in window.get("roster262",{}).get("evidence",{}).values()
                                            for i in note.get("frames",())),
                                          *(r["frame"] for r in window["observations"])}),
               "review_basis": "observed_route_and_receipt" if derived else
                               "source_bound_reviewed_route" if evidence else None,
               "review_manifest_sha256": self.review_manifest_hash if confirmed_review else None,
               "pending_reasons": reasons}
        if window.get("proof93", {}).get("status") == "resolved":
            raw["evidence_frames"] = sorted(set(raw["evidence_frames"]) | {i for i, _ in proof.clock})
        if "balance181" in window:
            raw["evidence_frames"] = sorted(set(raw["evidence_frames"]) | {i for i,_ in proof.clock})
        if route["actions"]:
            raw["observed_route"] = route
        board = evidence["board"] if evidence else window["observations"][-1]["board"]
        board_raw = ",".join(board or ())
        with transaction(self.db) as conn:
            prior = conn.execute("SELECT id,review_status FROM hands WHERE external_key=?",
                                 (key,)).fetchone()
            if prior is None:
                prior = matching_terminal(conn, self.sha256, room, dealer, board_raw, window["start"],
                                          window["terminal_frames"])
            if prior is None:
                prior = matching_partial(conn, self.sha256, room, dealer, board_raw, window["start"], end,
                                         window["terminal_frames"])
            if prior:
                if derived:
                    saved = conn.execute("SELECT raw_json,settlement_json FROM hands WHERE id=?",
                                         (prior["id"],)).fetchone()
                    prior_receipt = json.loads(saved["settlement_json"] or "null")
                    if prior_receipt and any(prior_receipt.get(key) != derived[key]
                                             for key in ("winner", "pot", "refund", "payout", "net", "board")):
                        audit_event(conn, "replay_settlement_conflict", {
                            "observed": derived, "stored": prior_receipt, "frames": raw["evidence_frames"]},
                            hand_id=prior["id"])
                        self.events.append({"id": prior["id"], "result": "review_conflict", "status": "pending",
                                            "end_frame": end, "terminal_frames": window["terminal_frames"]})
                        self.active = None
                        return
                promoted = prior["review_status"] == "pending" and verified
                if promoted:
                    self.promote(conn, prior["id"], window, evidence, actions, refunds,
                                 derived=derived, mode=mode, replacement_raw=raw)
                enriched = bool(prior["review_status"] == "pending" and derived and not promoted
                                and prior_receipt is None)
                if enriched:
                    earlier = json.loads(saved["raw_json"])
                    raw["previous_pending_reasons"] = earlier["pending_reasons"]
                    raw["evidence_frames"] = sorted(set(raw["evidence_frames"]) | set(earlier["evidence_frames"]))
                    conn.execute("DELETE FROM events WHERE hand_id=?", (prior["id"],))
                    conn.execute("DELETE FROM roster WHERE hand_id=?", (prior["id"],))
                    self.save_roster(conn, prior["id"], window, evidence, actions, refunds, derived=derived)
                    conn.execute("""UPDATE hands SET board_raw=?,raw_json=?,content_hash=?,settlement_json=?,
                                    sb=?,bb=?,mode=? WHERE id=?""",
                                 (board_raw, json_text(raw), digest(raw), json_text(evidence),
                                  *evidence["blinds"], mode, prior["id"]))
                    audit_event(conn, "replay_receipt_added", {"frames": raw["evidence_frames"]}, hand_id=prior["id"])
                outcome = "completed" if promoted else "evidence_added" if enriched else "duplicate_skipped"
                self.events.append({"id": prior["id"], "result": outcome,
                                    "status": "verified" if promoted else prior["review_status"], "end_frame": end,
                                    "terminal_frames": window["terminal_frames"]})
                self.active = None
                return
            conn.execute("""INSERT INTO sources(locator,sha256,adapter,platform,imported_utc)
                       VALUES(?,?,'offline_replay','wepoker',?) ON CONFLICT DO NOTHING""",
                         (str(self.source), self.sha256, utc_now()))
            source_id = conn.execute(
                "SELECT id FROM sources WHERE locator=? AND sha256=? AND platform='wepoker'",
                (str(self.source), self.sha256)).fetchone()[0]
            hand_id = conn.execute("""INSERT INTO hands(source_id,external_key,content_hash,legacy_source,
                    table_key,timestamp_raw,timestamp_basis,button_seat,board_raw,raw_json,settlement_json,
                    review_status,sb,bb,mode)
                    VALUES(?,?,?,'offline_replay',?,?,'video_offset',?,?,?,?,?,?,?,?)""",
                (source_id, key, digest(raw), room, f"frame:{window['start']}", dealer,
                 board_raw, json_text(raw), json_text(evidence) if evidence else None, status,
                 *(evidence.get("blinds", (3, 6)) if evidence else (None, None)), mode)).lastrowid
            self.save_roster(conn, hand_id, window, evidence, actions, refunds,
                             derived=derived, verified=verified)
            audit_event(conn, "offline_replay_hand", {"result": status, "frames": raw["evidence_frames"],
                        "pending_reasons": reasons}, source_id=source_id, hand_id=hand_id, external_key=key)
        self.active = None
        self.events.append({"id": hand_id, "result": "inserted", "status": status, "end_frame": end,
                            "table": room, "streets": window["street_order"], "reasons": reasons,
                            "terminal_frames": window["terminal_frames"],
                            "evidence_frames": raw["evidence_frames"]})

    def evidence_names(self, window, evidence, derived):
        seats = set(range(1, 10))-set(evidence.get("undealt", ()))
        if not derived or window.get("receipt_review_confirmed"):
            return {seat: self.review["players"][seat-1] for seat in seats}
        roster = window.get("roster262")
        if roster and roster["status"] == "verified":
            return {int(seat):name for seat,name in roster["names"].items() if int(seat) in seats}
        return {seat: next(iter(items)) for seat, items in window["seat_names"].items()
                if seat in seats and len(items) == 1}

    def unconfirmed160(self, window, evidence, names):
        """An unreviewed OCR string cannot create an identity in recorded compact games."""
        missing = []
        for seat in sorted(set(range(1, 10)) - set(evidence.get("undealt", ()))):
            name = names.get(seat)
            if name in self.canonical_names:
                continue
            manual = window.get("manual160", {}).get(seat)
            if not (name and manual and manual["name"] == name and
                    window["start"] <= manual["frame"] < window["terminal_frames"][0]):
                missing.append(seat)
        return missing

    def check_roster(self, evidence, observed, mode):
        from .offline_review.roster262 import usable
        seats = set(range(1, 10))-set(evidence.get("undealt", ()))
        names = [observed.get(seat) for seat in seats]
        if (len(seats) < 2 or not mode
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or any(name not in self.canonical_names and not usable(name) for name in names)
                or len({self.canonical_names.get(name, name) for name in names}) != len(names)):
            raise ValueError("Completed record needs a confirmed game and distinct names for all dealt seats.")

    def promote(self, conn, hand_id, window, evidence, actions, refunds, *,
                derived=None, mode=None, replacement_raw=None):
        saved = conn.execute("SELECT raw_json FROM hands WHERE id=? AND review_status='pending'",
                             (hand_id,)).fetchone()
        if saved is None:
            raise ValueError("Only pending replay records can be completed.")
        raw = json.loads(saved["raw_json"])
        previous = raw["pending_reasons"]
        if replacement_raw is not None and derived:
            raw = {**replacement_raw, "evidence_frames": sorted(set(raw["evidence_frames"]) |
                                                                 set(replacement_raw["evidence_frames"]))}
        raw["previous_pending_reasons"] = previous
        raw["pending_reasons"] = []
        raw["review_basis"] = "observed_route_and_receipt" if derived else "source_bound_reviewed_route"
        raw["review_manifest_sha256"] = (
            self.review_manifest_hash if not derived or window.get("receipt_review_confirmed") else None)
        completion_frames = window["receipt_frames"] if derived else evidence["frames"]
        raw["completion_evidence_frames"] = completion_frames
        raw["evidence_frames"] = sorted(set(raw["evidence_frames"]).union(completion_frames,
                                                                        window["terminal_frames"]))
        conn.execute("DELETE FROM preflop_opportunities WHERE hand_id=?", (hand_id,))
        conn.execute("DELETE FROM events WHERE hand_id=?", (hand_id,))
        conn.execute("DELETE FROM roster WHERE hand_id=?", (hand_id,))
        self.save_roster(conn, hand_id, window, evidence, actions, refunds, derived=derived, verified=True)
        conn.execute("""UPDATE hands SET review_status='verified',sb=?,bb=?,mode=?,board_raw=?,
                        raw_json=?,content_hash=?,settlement_json=? WHERE id=?""",
                     (*evidence.get("blinds", (3, 6)), mode, ",".join(evidence["board"]), json_text(raw), digest(raw),
                      json_text(evidence), hand_id))
        audit_event(conn, "offline_replay_completed", {"frames": completion_frames,
                    "source_sha256": self.sha256, "manifest_sha256": raw["review_manifest_sha256"],
                    "previous_pending_reasons": raw["previous_pending_reasons"]},
                    hand_id=hand_id)

    def complete(self, hand_id):
        with transaction(self.db) as conn:
            saved = conn.execute("""SELECT h.review_status,h.raw_json FROM hands h JOIN sources s ON s.id=h.source_id
                                    WHERE h.id=? AND h.legacy_source='offline_replay' AND s.sha256=?""",
                                 (hand_id, self.sha256)).fetchone()
            if saved is None:
                raise ValueError("Replay record and original media hash do not match.")
            if saved["review_status"] == "verified":
                return "already_complete"
            if saved["review_status"] != "pending":
                raise ValueError("Only pending replay records can be completed.")
            window = json.loads(saved["raw_json"])
            evidence = self.reviewed_match(window, window["end_frame"], supplement=True)
            if evidence is None:
                raise ValueError("Completion evidence must uniquely match the recorded hand and terminal window.")
            from import_232726_reviewed import verified_actions
            actions, refunds = verified_actions(evidence)
            mode = self.review.get("mode")
            self.check_roster(evidence, self.evidence_names(window, evidence, False), mode)
            self.promote(conn, hand_id, window, evidence, actions, refunds, mode=mode)
        return "completed"

    def save_roster(self, conn, hand_id, window, evidence, actions, refunds, *, derived=None, verified=False):
        if evidence:
            seats = set(range(1, 10))-set(evidence.get("undealt", ()))
            names = self.evidence_names(
                {**window, "receipt_review_confirmed": verified and window.get("receipt_review_confirmed")},
                evidence, derived)
        else:
            seats = set(window["seen_seats"]) | set(window["seat_names"])
            names = {seat: next(iter(items)) for seat, items in window["seat_names"].items() if len(items) == 1}
        canonical = {}
        for seat, name in names.items():
            existing = resolve(conn, "wepoker", name, suggest=False)["player_id"]
            if existing is not None:
                canonical[seat] = conn.execute("SELECT canonical_name FROM players WHERE id=?",
                                                (existing,)).fetchone()[0]
            elif name in self.canonical_names or verified:
                canonical[seat] = self.canonical_names.get(name, name)
        repeats = Counter(canonical.values())
        if verified and any(value != 1 for value in repeats.values()):
            raise ValueError("Conflicting player identities in completed roster.")
        for seat in sorted(seats):
            target = canonical.get(seat)
            player = ensure_player(conn, "wepoker", target) if target and repeats[target] == 1 else None
            conn.execute("""INSERT INTO roster(hand_id,ordinal,player_id,observed_name,seat,dealt)
                            VALUES(?,?,?,?,?,?)""",
                         (hand_id, seat, player, names.get(seat, ""), seat, 1 if evidence else None))
        if not actions:
            return
        events = list(actions)
        events.extend(dict(player=seat, street=actions[-1]["street"], kind="refund", amount=amount,
                           raw_amount=amount, semantics="incremental", provenance="inferred")
                      for seat, amount in refunds)
        conn.executemany("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,amount,raw_amount,
                         amount_semantics,raw_json,provenance) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                         ((hand_id, seq, event["player"], event["street"], event["kind"], event["amount"],
                           json_text(event["raw_amount"]), event["semantics"], json_text(event), event["provenance"])
                          for seq, event in enumerate(events, 1)))
        if verified:
            rows, _ = opportunities(seats, actions, *evidence.get("blinds", (3, 6)))
            store_opportunities(conn, hand_id, rows)
