"""Join direct desktop evidence to a player-based squid ledger.

A local token tracks one confirmed occupation only. It is not a database
identity and is never enough to establish that an absent player returned.
"""
from hashlib import sha256

from ..hero60 import COVERED
from ..ledger163 import Ledger
from ..round162 import Round
from ..seat_rules import blind_seats
from ..squid86 import BADGES, COUNTERS, SEATS


def _read(obs, key, allowed=None):
    f = obs.fields.get(key)
    if (f is not None and .78 <= f.confidence <= 1 and "conflict" not in (f.reason or "")
            and (allowed is None or f.reason in allowed)):
        return f.value


def _opening(state, obs, ante, *, confirmed225=()):
    """The ante total, occupied seats and physical forced posts must agree."""
    if state.street != "preflop" or state.status != "ok":
        return ()
    occupied = {s: _read(obs, f"seat.{s}.occupied") for s in SEATS}
    for s in confirmed225:
        if occupied[s] is None:
            occupied[s] = True
    if any(type(x) is not bool for x in occupied.values()):
        return ()
    dealt = tuple(s for s in SEATS if occupied[s] and _read(obs, f"seat.{s}.not_dealt") is not True)
    if (len(dealt) < 2 or state.dealer not in dealt or _read(obs, "dealer") != state.dealer
            or _read(obs, "pot.collected") != ante * len(dealt)):
        return ()
    bets = {s: _read(obs, f"seat.{s}.bet") for s in SEATS}
    if (any(type(n) is not int or n < 0 or (n and s not in dealt) for s, n in bets.items())
            or _read(obs, "pot.total") != ante * len(dealt) + sum(bets.values())):
        return ()
    sb, bb = blind_seats(state.dealer, dealt)
    return dealt if bets[sb] >= ante and bets[bb] >= 2 * ante else ()


def _identity(row):
    if row.player is not None and row.status == "known":
        material = "id:" + str(row.player)
    elif row.manual and row.name:
        material = "manual:" + row.name
    else:
        return None
    return "id." + sha256(material.encode()).hexdigest()


class Dynamic164:
    """Session-local evidence. Only __call__ may authorize a decision snapshot."""
    def __init__(self, bb, *, panel_names=False):
        self.bb = bb
        self.panel_names = panel_names
        self.reset()

    def reset(self):
        self._opening225 = None
        self._anchor218 = self._locks218 = None
        self._settled218 = None
        self._veto218 = False
        self.review_epoch206 = 0
        self.ledger = Ledger(bb=self.bb)
        self.latest = dict(status="blocked", detail="等待本轮参与名单")
        self.dealt = ()
        self.hand_id = self.room = self._frame = self._candidate = None
        self._trail = self._restart = None
        self._bridge205 = self._last205 = None
        self._badge204 = None
        self._token = {}
        self._away245 = {}
        self._not_dealt245 = {}
        self._names216 = {}
        self._blind = self._blind_pair = None
        self._posts = {}
        self._faces = {}
        self._corrections = {}
        self._dynamic = False
        self._eligible = False
        self._covered = None
        self._ids = None
        self._serial = 0
        self._sample = None
        self._opening_hand = None
        self._gap = self._edited = False

    def _result(self, status, detail, *, hero=False):
        s, o = self._frame
        out = dict(status=status, detail=detail, hand_id=s.hand_id, frame_id=o.frame_id,
                   revision=s.revision, capture_ns=o.capture_ns)
        if status == "verified":
            out.update(round=self.ledger.current.as_dict(),
                       seats={str(k): v for k, v in self.ledger.seats.items()},
                       hero_recovered=hero)
            if self._locks218:
                out["locks218"] = self._locks218
            if self._away245:
                out["away245"] = dict(self._away245)
            if (self.panel_names and not self._edited and not self._gap
                    and (not self._locks218 or self._locks218["cross_hand"])):
                self._anchor218 = dict(hand=s.hand_id, frame=o.frame_id, stamp=o.capture_ns,
                    room=self.room, source=o.source_id, calibration=o.calibration_id,
                    table=getattr(s,"table_id",None), serial=self.ledger.serial,
                    epochs=tuple(self._ids.occupant_generation), dealer=s.dealer)
                self._settled218 = None
        self.latest = out
        return dict(out)

    def _block(self, message):
        return self._result("blocked", message)

    def _unavailable(self, row):
        return row.status == "empty" or (not self.panel_names and row.status == "conflict")

    def _rows(self, identities):
        if self.panel_names and hasattr(identities, "panel_rows216"):
            return identities.panel_rows216()
        return identities.rows()

    def _moves216(self, identities):
        if not self.panel_names:
            return identities.transitions
        return {s:v for s,v in identities.transitions.items() if not v or v[0]!="named"}

    def seat_proof216(self, state, observation, seat):
        """Bind a non-dealt occupied seat without relying on transient nickname OCR."""
        ids = self._ids
        if (not self._eligible or not ids or not self._frame or self._frame[1] is not observation
                or state.hand_id != self.hand_id or state.revision != self._frame[0].revision
                or ids.room_changed or self._gap or seat in self._moves216(ids)):
            return None
        return (ids.room, ids.occupant_generation[seat])

    def _panel_players(self, rows, generations):
        """Keep immutable participation tokens across edits of panel labels.

        Only a new occupation requires lookup by name. Two occupied seats
        cannot share a token even if their panel names or database IDs match.
        """
        names = {s: _identity(rows[s-1]) for s in self.dealt}
        seats = {s: self._token[s][1] for s in self.dealt
                 if s in self._token and self._token[s][0] == generations[s]}
        aliases = self._names216.copy()
        for s, player in seats.items():
            if names[s]:
                aliases[player] = names[s]
        for s in self.dealt:
            if s in seats:
                continue
            name = names[s]
            matches = [p for p, known in aliases.items() if name and known == name]
            player = None
            if name and list(names.values()).count(name) == 1:
                if len(matches) == 1 and matches[0] not in seats.values():
                    player = matches[0]
                elif not matches and name not in aliases:
                    player = name
            if not player:
                self._serial += 1
                player = f"local.{self._serial}"
            seats[s] = player
            if name:
                aliases[player] = name
        self._names216 = aliases
        for s, player in seats.items():
            self._token[s] = generations[s], player
        return {s: seats[s] for s in self.dealt}

    def _players(self, identities):
        rows = self._rows(identities)
        self._corrections.clear()
        result = {}
        generations = identities.occupant_generation
        if self.panel_names:
            moves = self._moves216(identities)
            if any(self._unavailable(rows[s-1]) or s in moves for s in self.dealt):
                raise ValueError("座位变动待确认")
            return self._panel_players(rows, generations)
        for seat in self.dealt:
            epoch = generations[seat]
            row = rows[seat-1]
            if row.status in ("empty", "conflict") or seat in identities.transitions:
                raise ValueError("座位身份冲突或换人待确认")
            name = _identity(row)
            old = self._token.get(seat)
            if old and old[0] == epoch:
                player = old[1]
                if name and name != player:
                    # Only an explicit identity correction may replace an
                    # already committed ID. Never count it as a fresh player.
                    if self.ledger.seats.get(seat) == player:
                        self._corrections[seat] = name
                    else:
                        player = name
            else:
                self._serial += 1
                player = name or f"local.{self._serial}"
            self._token[seat] = (epoch, player)
            result[seat] = player
        if len(set(result.values())) != len(result):
            raise ValueError("出现重复参轮身份")
        return result

    def _blind_stamp(self, state, o, identities):
        """Only an unaltered forced-post opening may bridge one hidden seat."""
        if (self.ledger.current or self._gap or self._edited or not self._opening_hand
                or state.street != "preflop" or state.dealer != _read(o, "dealer")
                or self._moves216(identities) or _read(o, "seat.1.occupied") is not True):
            return None
        left = _read(o, "squid.remaining", COUNTERS)
        bets = tuple(_read(o, f"seat.{s}.bet") for s in SEATS)
        ante = self.bb // 2
        if (type(left) is not int or left < 1 or state.squid_remaining != left
                or _read(o, "pot.collected") != ante*(left + 1)
                or _read(o, "pot.total") != ante*(left + 4)
                or any(type(n) is not int for n in bets)
                or sorted(bets) != [0]*7 + [ante, self.bb]):
            return None
        return (o.source_id, o.calibration_id, identities.room, state.hand_id, state.dealer,
                left, bets, tuple(identities.occupant_generation),
                tuple(_read(o, f"seat.{s}.not_dealt") is True for s in SEATS))

    def _opening_evidence(self, state, o, identities):
        """The initial frame can lack one occupancy reading, but no badges.
        Keep its evidence only until the next frame. No seat becomes eligible
        until _opening itself succeeds on the new observation.
        """
        previous, self._blind = self._blind, None
        if self.ledger.current or self._candidate or (self.dealt and not previous):
            return
        stamp = self._blind_stamp(state, o, identities)
        if not stamp:
            return
        if not self.dealt:
            occupied = tuple(_read(o, f"seat.{s}.occupied") for s in SEATS)
            if occupied.count(None) != 1 or _read(o, "squid.seat.1", BADGES["absent"]) != "absent":
                return
            self._blind = stamp, o, occupied
            return
        if previous and stamp == previous[0] and 1 in self.dealt and self.dealt == _opening(state, o, self.bb // 2):
            _, earlier, occupied = previous
            if (earlier.frame_id != o.frame_id and 0 < o.capture_ns-earlier.capture_ns < 2_000_000_000
                    and all(value is None or value is _read(o, f"seat.{s}.occupied")
                            for s, value in enumerate(occupied, 1))
                    and all(_read(earlier, f"squid.seat.{s}", BADGES["absent"]) == "absent"
                            for s in self.dealt)
                    and all(_read(earlier, f"squid.seat.{s}") != "present" for s in SEATS)):
                self._blind_pair = earlier.frame_id, earlier.capture_ns

    def _continuity(self, state, o, identities, gap):
        """Check false portrait changes during an uninterrupted active hand.

        Only an anonymous, seated non-holder can keep the *participation*
        token. Never transfer a badge, profile, name, or database identity.
        A matching prior portrait alone is insufficient. A resolved animation
        must also span three consecutive samples of the same live posting,
        stack, direct empty badge, counter and dealer. A new or returning
        occupant is dealt only next hand and cannot inherit a live post.
        """
        from .identities import avatar_match

        previous, self._posts = self._posts, {}
        prior = self.ledger.current
        if not prior or self._edited or self.room != identities.room:
            self._faces.clear()
            return
        # Portrait references contain no ledger values. After a gap even
        # these cannot be consulted until two new direct scans of the
        # entire lineup have restored the ledger and cleared _gap.
        stable = (not gap and not self._gap and o.status == "ok" and _read(o, "surface") == "table"
                  and state.hand_id and state.evidence == o.frame_id
                  and _read(o, "hand.settlement_banner") is False
                  and not _read(o, "hand.squid_settlement_animation")
                  and not _read(o, "hand.external_transfers"))
        seats = self.ledger.seats
        epochs = identities.occupant_generation
        for seat, token in seats.items():
            prefix = f"seat.{seat}."
            old = self._token.get(seat)
            occupied = _read(o, prefix + "occupied")
            if (not old or old[1] != token or not token.startswith("local.")
                    or token in prior.holders or occupied is False
                    or _read(o, prefix + "not_dealt") is True):
                self._faces.pop(seat, None)
                continue
            if not stable or occupied is not True:
                continue
            portrait = _read(o, prefix + "avatar_signature")
            if not isinstance(portrait, str) or not portrait or _read(o, f"squid.seat.{seat}", BADGES["absent"]) != "absent":
                continue
            pending = self._moves216(identities).get(seat)
            epoch = epochs[seat]
            seen = self._faces.setdefault(seat, [])
            if not pending and epoch == old[0]:
                if state.status in ("ok", "amount_unconfirmed"):
                    seen.append((token, portrait))
                    # Preserve the original pose alongside a short window
                    # of recent poses. Old portraits can veto a mistaken
                    # match but can never bridge an observed vacancy.
                    del seen[4:-24]
                continue
            if (not seen or state.status != "ok" or not self.dealt or seat not in self.dealt
                    or (pending and pending[0] != "replaced") or _read(o, prefix + "name")
                    or _read(o, "dealer") != state.dealer or not state.dealer
                    or _read(o, "squid.remaining", COUNTERS) != state.squid_remaining
                    or type(state.squid_remaining) is not int):
                continue
            amount = _read(o, prefix + "bet")
            stack = _read(o, prefix + "stack")
            if (type(stack) is not int or stack <= 0 or type(amount) is not int or amount < 0
                    or not amount and self.ledger.hand_id != state.hand_id):
                continue
            key = (state.hand_id, state.street, state.dealer, state.squid_remaining,
                   stack, amount, old, o.source_id, o.calibration_id)
            last = previous.get(seat)
            matches = (last and last[0] == key and last[1] != o.frame_id
                       and 0 < o.capture_ns - last[2] < 2_000_000_000
                       and avatar_match(last[3], portrait) is True)
            if pending and epoch == old[0]:
                self._posts[seat] = (key, o.frame_id, o.capture_ns, portrait,
                                     last[4]+1 if matches else 1)
            elif (matches and last[4] >= 2 and epoch == old[0]+1 and not pending
                  and self._rows(identities)[seat-1].status == "pending"
                  and not _identity(self._rows(identities)[seat-1])):
                # Historical portraits can only corroborate this set of
                # fresh readings. The ledger still checks every fish count.
                hits = 0
                for name, face in reversed(seen):
                    if name == token and avatar_match(face, portrait) is True:
                        hits += 1
                        if hits == 2:
                            self._token[seat] = epoch, token
                            break

    def _boundary199(self, state, o, identities, gap):
        """A stale segment can restart only across a directly observed payout.

        A table mismatch during an animation contributes no evidence. A gap,
        an explicit contradiction or a room switch invalidates the sequence.
        The new round needs its own clean pair after seat transitions settle.
        """
        old = self.ledger.current
        trail = self._trail
        if (gap or not self._gap or self._edited or not old or old.complete or old.blocked
                or identities.room_changed or _read(o, "identity.room_change")
                or _read(o, "hand.external_transfers") or getattr(state, "money_conflict", None)
                or _read(o, "surface") not in (None, "table")):
            self._trail = None
            return
        scope = (o.source_id, identities.room, self.ledger.hand_id)
        mark = (o.frame_id, o.capture_ns)
        if trail and (trail["scope"] != scope or mark[0] == trail["last"][0]
                      or not 0 < mark[1] - trail["last"][1] < 2_000_000_000
                      or mark[1] - trail["first"][1] > 30_000_000_000):
            self._trail = None
            return
        if trail:
            trail["last"] = mark
            if state.status != "ok":
                trail.pop("clean", None)
        if o.status != "ok" or _read(o, "surface") != "table":
            return
        if trail and (o.calibration_id != trail["layout"] or
                      _read(o, "table_id") not in (None, trail["room"])):
            self._trail = None
            return
        keys = ("squid.remaining", "dealer", "hand.settlement_banner",
                *(f"squid.seat.{s}" for s in SEATS))
        if any("conflict" in (o.fields[k].reason or "") for k in keys if k in o.fields):
            self._trail = None
            return
        left = _read(o, "squid.remaining", COUNTERS)
        if not trail and left != 1:
            return
        owners = []
        for seat in SEATS:
            key = f"squid.seat.{seat}"
            badge = _read(o, key)
            owners.append(badge if badge in BADGES and o.fields[key].reason in BADGES[badge] else None)
        all_seated = all(_read(o, f"seat.{s}.occupied") is True and
                         _read(o, f"seat.{s}.not_dealt") is not True for s in SEATS)
        button = _read(o, "dealer")
        banner = _read(o, "hand.settlement_banner")
        good = (state.status == "ok" and state.hand_id and state.evidence == mark[0]
                and banner is False and all_seated and type(button) is int and button in SEATS
                and state.dealer == button and type(left) is int and state.squid_remaining == left
                and tuple(state.squid_owners or ()) == tuple(owners) and None not in owners)
        stacks = [_read(o, f"seat.{s}.stack") for s in SEATS]
        complete = all(type(n) is int and n >= 0 for n in stacks)
        if (good and left == 1 and owners.count("present") == 7 and complete
                and not self._moves216(identities) and not _read(o, "hand.squid_settlement_animation")):
            held = [s for s in SEATS if owners[s-1] == "present"]
            key = (state.hand_id, button, held, stacks, tuple(identities.occupant_generation))
            if trail and trail["key"] == key and not trail.get("paid"):
                trail["first"] = trail["tail"]
                trail["pair"] = [trail["tail"], mark]
                trail["tail"] = mark
            else:
                self._trail = dict(scope=scope, first=mark, tail=mark, last=mark, key=key,
                                   layout=o.calibration_id, room=_read(o,"table_id"))
            return
        if not trail or not trail.get("pair"):
            return
        hand, dealer, held, before, epochs = trail["key"]
        if banner is True:
            if not trail.get("banner"):
                if (mark[1] - trail["tail"][1] >= 2_000_000_000 or button != dealer):
                    self._trail = None
                    return
                trail["banner"] = True
            if (state.status == "hand_settled" and all_seated and button == dealer and complete
                    and owners == ["absent"]*9 and left is None and state.evidence == mark[0]
                    and tuple(identities.occupant_generation) == epochs
                    and all(stacks[s-1]-before[s-1] == old.payment_per_winner for s in held)):
                trail.update(paid=stacks, settlement=mark)
            return
        if state.status != "ok":
            return
        if state.hand_id == hand:
            if (left not in (None, 1) or button != dealer or trail.get("paid")
                    or any(v is not None and (v == "present") != (s in held)
                           for s,v in enumerate(owners,1))):
                self._trail = None
            return
        if (not trail.get("paid") or button != (dealer-1 or 9) or left != 8
                or state.squid_remaining != left or "present" in owners
                or _read(o, "hand.squid_settlement_animation")):
            self._trail = None
            return
        if not trail.get("opening"):
            if state.hand_start_kind != "opening" or not good or _opening(state, o, self.bb//2) != SEATS:
                self._trail = None
                return
            trail["opening"] = state.hand_id
        if trail["opening"] != state.hand_id:
            self._trail = None
            return
        if (not good or self._moves216(identities) or not complete
                or _opening(state, o, self.bb//2) != SEATS):
            trail.pop("clean", None)
            return
        rows = self._rows(identities)
        if any(self._unavailable(row) for row in rows):
            self._trail = None
            return
        opening = [stacks[s-1] + _read(o, f"seat.{s}.bet") + self.bb//2 for s in SEATS]
        if opening != trail["paid"]:
            self._trail = None
            return
        epochs_now = tuple(identities.occupant_generation), (() if self.panel_names else tuple(map(_identity, rows)))
        last = trail.get("clean")
        trail["clean"] = mark, epochs_now
        if last and last[1] == epochs_now and 0 < mark[1]-last[0][1] < 2_000_000_000:
            evidence = [*trail["pair"], trail["settlement"], last[0], mark]
            self._restart = dict(frames=[f for f,t in evidence], stamps=[t for f,t in evidence],
                                 prior_hand=self.ledger.hand_id, button=dealer, next_button=button,
                                 holders=held, before=before, paid=trail["paid"], opening=opening)

    def _opening_badge(self, state, o, identities, gap):
        """Remember a directly visible badge *during* the forced posts.

        The opening may still await its hand ID. Never use this sample until
        a confirmed opening has the same button, unchanged forced posts,
        participants, hero stack and direct peer badges. It cannot establish
        a new holder, a new participant, a new round or an absent returnee.
        """
        saved, self._badge204 = self._badge204, None
        prior = self.ledger.current
        if (not prior or prior.remaining != 1 or prior.complete or prior.blocked
                or gap or self._gap or self._edited or identities.room_changed
                or identities.room != self.room or self._moves216(identities)
                or o.status != "ok" or state.evidence != o.frame_id
                or _read(o, "surface") != "table" or _read(o, "identity.room_change")
                or _read(o, "hand.settlement_banner") is not False
                or _read(o, "hand.squid_settlement_animation") or _read(o, "hand.external_transfers")
                or getattr(state, "money_conflict", None)):
            return
        pending = not state.hand_id and state.status in (
            "opening_evidence_unconfirmed", "awaiting_confirmation")
        if not pending and (state.status != "ok" or state.street != "preflop"
                            or state.hand_id == self.ledger.hand_id or not saved):
            return
        seats = self.ledger.seats
        hero = seats.get(1)
        if hero not in prior.holders:
            return
        occupied = tuple(_read(o, f"seat.{s}.occupied") for s in SEATS)
        if (any(type(x) is not bool for x in occupied)
                or any(_read(o, f"seat.{s}.not_dealt") is True for s in SEATS)):
            return
        active = tuple(s for s in SEATS if occupied[s-1])
        rows = self._rows(identities)
        epochs = tuple(identities.occupant_generation)
        if (1 not in active or len(active) < 2 or not set(active) <= set(seats)
                or any(self._token.get(s) != (epochs[s], seats[s])
                       or self._unavailable(rows[s-1]) for s in active)
                or any(seats[s] not in prior.holders for s in set(seats)-set(active))):
            return
        dealer = _read(o, "dealer")
        left = _read(o, "squid.remaining", COUNTERS)
        stack = _read(o, "seat.1.stack")
        ante = self.bb//2
        if (type(dealer) is not int or dealer not in active or type(left) is not int or left != 1
                or type(stack) is not int or stack <= 0 or _read(o,"pot.collected") != ante*len(active)
                or _read(o,"pot.total") != ante*(len(active)+3)):
            return
        sb, bb = blind_seats(dealer, active)
        for seat in SEATS:
            bet = _read(o, f"seat.{seat}.bet")
            expected_bet = ante if seat == sb else self.bb if seat == bb else 0
            if bet not in (None, expected_bet) or _read(o, f"seat.{seat}.bet_candidate") not in (None, expected_bet):
                return
            if seat != 1:
                key = f"squid.seat.{seat}"
                if seat not in active:
                    if _read(o, key) == "present":
                        return
                else:
                    expected = "present" if seats[seat] in prior.holders else "absent"
                    if _read(o, key, BADGES[expected]) != expected:
                        return
        stamp = (o.source_id, o.calibration_id, identities.room, self.ledger.hand_id, epochs,
                 dealer, active, stack, left, _read(o, "table_id"))
        names = () if self.panel_names else tuple(_identity(rows[s-1]) for s in active)
        field = o.fields.get("squid.seat.1")
        if pending and _read(o, "squid.seat.1", BADGES["present"]) == "present":
            self._badge204 = (stamp, names, o.frame_id, o.capture_ns, None, o.frame_id, o.capture_ns)
            return
        if not saved or not field or field.value is not None:
            return
        key, known, frame, start, bound, previous, last = saved
        if (key != stamp or previous == o.frame_id or frame == o.frame_id or not last < o.capture_ns
                or not 0 < o.capture_ns - start < 2_000_000_000
                or any(a and b and a != b for a,b in zip(known, names))):
            return
        if pending:
            if bound or field.reason not in ("bottom_avatar_unconfirmed", COVERED):
                return
        elif (field.reason != COVERED or state.squid_remaining != left
              or not (bound == state.hand_id or not bound and state.hand_start_kind == "opening")
              or state.squid_owners and state.squid_owners[0] not in (None, "present")
              or _opening(state, o, ante) != active):
            return
        self._badge204 = (stamp, known, frame, start, state.hand_id, o.frame_id, o.capture_ns)

    def _carry205(self, state, o, identities, gap):
        """Veto a spurious local token change during a payout animation.

        This does not restore a name or badge. Both hands must show the same
        badge directly. No prior stack, profile or seat gets written back.
        """
        from .identities import avatar_match

        log = self.ledger
        old = log.current
        last, self._last205 = self._last205, (o.capture_ns, o.frame_id)
        if (not old or old.blocked or old.complete or old.remaining <= 1
                or len(old.seated) != 9 or not last or last[1] == o.frame_id
                or not 0 < o.capture_ns-last[0] < 2_000_000_000
                or gap or self._gap or self._edited or self.room != identities.room
                or o.status != "ok" or _read(o, "surface") != "table"
                or _read(o, "identity.room_change") or _read(o, "hand.squid_settlement_animation")
                or _read(o, "hand.external_transfers")):
            self._bridge205 = None
            return
        button = _read(o, "dealer")
        left = _read(o, "squid.remaining", COUNTERS)
        if self._bridge205 and self._bridge205["hand"] != log.hand_id:
            self._bridge205 = None
        same = (state.hand_id == log.hand_id and state.evidence == o.frame_id
                and state.status in ("ok","amount_unconfirmed")
                and _read(o, "hand.settlement_banner") is False
                and type(button) is int and button == state.dealer and button in SEATS
                and left == old.remaining and not getattr(state, "money_conflict", None))
        if not self._bridge205:
            if not same:
                return
            self._bridge205 = dict(hand=log.hand_id, dealer=button, old={}, new={},
                                   scope=(o.source_id, o.calibration_id, identities.room))
        bridge = self._bridge205
        if (bridge["scope"] != (o.source_id,o.calibration_id,identities.room)
                or any(_read(o, f"seat.{s}.occupied") is False
                       or _read(o, f"seat.{s}.not_dealt") is True for s in SEATS)):
            self._bridge205 = None
            return
        closing = bridge.get("close")
        if closing is not None and o.capture_ns-closing >= 30_000_000_000:
            self._bridge205 = None
            return
        if (_read(o, "hand.settlement_banner") is True and state.status == "hand_settled"
                and button == bridge["dealer"] and not closing):
            bridge["close"] = o.capture_ns
        upcoming = (closing and state.status == "ok" and state.street == "preflop"
                    and state.hand_id and state.hand_id != log.hand_id and state.evidence == o.frame_id
                    and button == (bridge["dealer"]-1 or 9) and left in (old.remaining,old.remaining-1)
                    and _read(o, "hand.settlement_banner") is False
                    and _opening(state,o,self.bb//2)==SEATS)
        if state.hand_id and state.hand_id != log.hand_id:
            if not bridge.get("next"):
                if state.hand_start_kind != "opening" or not closing:
                    self._bridge205 = None
                    return
                bridge["next"] = state.hand_id
            if bridge["next"] != state.hand_id:
                self._bridge205 = None
                return
        if not upcoming and not (same and button == bridge["dealer"] and not closing):
            bridge["new"].clear()
            return
        rows = self._rows(identities)
        for seat, token in log.seats.items():
            prefix = f"seat.{seat}."
            row = rows[seat-1]
            epoch = identities.occupant_generation[seat]
            anchor = self._token.get(seat)
            if (not token.startswith("local.") or self._unavailable(row)
                    or _identity(row) or _read(o,prefix+"name")):
                bridge["old"].pop(seat,None)
                continue
            stack = _read(o,prefix+"stack")
            face = _read(o,prefix+"avatar_signature")
            badge = "present" if token in old.holders else "absent"
            if stack == 0:
                bridge["old"].pop(seat,None)
            if (not face or type(stack) is not int or stack<=0
                    or _read(o,prefix+"occupied") is not True
                    or _read(o,f"squid.seat.{seat}",BADGES[badge])!=badge):
                bridge["new"].pop(seat,None)
                continue
            if same:
                if anchor == (epoch,token) and seat not in self._moves216(identities):
                    items = bridge["old"].setdefault(seat,[])
                    items.append((o.capture_ns,stack,face,epoch))
                    del items[:-32]
                continue
            items = bridge["old"].get(seat,())
            if not items or epoch <= items[-1][3] or epoch > items[-1][3]+2:
                continue
            opening_stack = stack + self.bb//2 + _read(o,prefix+"bet")
            first = bridge["new"].get(seat)
            bridge["new"][seat] = o.capture_ns,face,opening_stack
            if (not first or first[2] != opening_stack or items[-1][1] != opening_stack
                    or seat in self._moves216(identities)
                    or not 0 < o.capture_ns-first[0] < 2_000_000_000
                    or avatar_match(first[1],face) is not True):
                continue
            # Old snapshots may include a transient ribbon. Require two
            # independent matches with the exact pre-post chip balance.
            hits = 0
            for stamp,previous,portrait,gen in reversed(items):
                if (0 < closing-stamp < 30_000_000_000 and previous == opening_stack
                        and gen == items[-1][3] and avatar_match(face,portrait) is True
                        and avatar_match(first[1],portrait) is True):
                    hits += 1
                    if hits == 2:
                        self._token[seat] = epoch, token
                        bridge["old"].pop(seat,None)
                        break

    def _reuse218(self, state, o, ids, seats, left, badges, folded=()):
        """Never change observation or state. Only the decision packet can use these facts."""
        a, r = self._anchor218, self.ledger.current
        if (not self.panel_names or not a or not r or r.complete or r.blocked or self._gap
                or self._edited or self._veto218 or ids.room_changed or a["room"]!=ids.room
                or a["serial"]!=self.ledger.serial or a["hand"]!=self.ledger.hand_id
                or a["source"]!=o.source_id or a["calibration"]!=o.calibration_id
                or a["table"]!=getattr(state,"table_id",None)
                or a["stamp"]>=o.capture_ns or a["frame"]==o.frame_id
                or seats!=self.ledger.seats or not state.squid_owners
                or len(state.squid_owners)!=9):
            return None
        relevant = set(seats).difference(folded)
        if any(a["epochs"][s]!=ids.occupant_generation[s] for s in relevant):
            return None
        cross = state.hand_id!=a["hand"]
        if cross:
            prefix, _, number = a["hand"].rpartition(":")
            if (not number.isdecimal() or state.hand_id!=f"{prefix}:{int(number)+1}"
                    or not self._opening_hand or r.remaining<2 or type(left) is not int
                    or left not in (r.remaining,r.remaining-1) or state.squid_remaining!=left):
                return None
        elif self._settled218==state.hand_id or a["dealer"]!=state.dealer:
            return None
        def agrees(key, value):
            raw = o.fields.get(key)
            return raw is None or ("conflict" not in (raw.reason or "") and raw.value in (None,value))
        if not cross and (state.squid_remaining not in (None,r.remaining)
                          or not agrees("squid.remaining",r.remaining)):
            self._veto218=True
            return None
        owners={}
        for s in relevant:
            expected = "present" if seats[s] in r.holders else "absent"
            if cross and expected=="absent":
                # A prior non-holder might have won. Only a current observation
                # (or the existing one-seat conservation proof) can say.
                continue
            if (state.squid_owners[s-1] not in (None,expected)
                    or not agrees(f"squid.seat.{s}",expected)):
                self._veto218=True
                return None
            if s not in badges:
                owners[str(s)]=expected
        if not owners and left is not None:
            return None
        return dict(owners=owners, remaining=r.remaining if left is None else None,
                    source_hand=a["hand"], source_frame=a["frame"], source_ns=a["stamp"],
                    cross_hand=cross, source_remaining=r.remaining, serial=a["serial"])

    def observe(self, state, observation, identities, *, gap=False):
        """Observe once per decoded frame, including hands with no hero decision."""
        o = observation
        if identities.room_changed or _read(o, "surface") == "lobby":
            self.reset()
        self._opening225 = None
        if (self.panel_names and self._frame and (self._eligible or self._frame[0].status=="awaiting_confirmation")
                and not gap and not self._gap and not self._edited and not identities.room_changed):
            self._opening225 = self._frame, self._epochs225, self.room
        self._epochs225 = tuple(identities.occupant_generation) if self.panel_names else ()
        self._locks218 = None
        self._veto218 = False
        if self.panel_names:
            last = self._frame[1] if self._frame else None
            if (gap or identities.room_changed or _read(o,"identity.room_change")
                    or _read(o,"hand.squid_settlement_animation") or _read(o,"hand.external_transfers")
                    or last and (last.source_id!=o.source_id or last.calibration_id!=o.calibration_id
                    or last.frame_id!=o.frame_id and not 0<o.capture_ns-last.capture_ns<2_000_000_000)):
                self._anchor218=None
            if _read(o,"hand.settlement_banner") is True:
                self._settled218=self.hand_id
        self._restart = None
        self._carry205(state, o, identities, gap)
        self._opening_badge(state, o, identities, gap)
        self._boundary199(state, o, identities, gap)
        self._blind_pair = None
        self._continuity(state, o, identities, gap)
        self._frame = (state, o)
        self._ids = identities
        self._eligible = False
        self._sample = None
        if gap:
            self.review_epoch206 += 1
            self._posts.clear()
            self._blind = self._candidate = self._covered = None
            self._gap = True
            return self._block("采集中断，等待重新核对")
        if (o.status != "ok" or _read(o, "surface") != "table" or state.status != "ok"
                or not state.hand_id or state.evidence != o.frame_id
                or _read(o, "hand.settlement_banner") is not False
                or _read(o, "hand.squid_settlement_animation") or _read(o, "hand.external_transfers")):
            self._blind = self._candidate = self._covered = None
            return self._block("等待有效牌桌画面")
        self.room = identities.room
        if self.hand_id != state.hand_id:
            self.hand_id = state.hand_id
            self._candidate = None
            self.dealt = ()
            self._opening_hand = state.hand_start_kind == "opening"
        self._eligible = True
        if not self.dealt:
            self.dealt = _opening(state, o, self.bb // 2)
        self._opening_evidence(state, o, identities)
        if not self.dealt:
            return self._block("等待本手前注与发牌名单")
        return self._observe_lineup(identities)

    def _covered225(self, identities, seats, left, held):
        """Bind direct prior badges after the opening roster becomes readable.

        First observation supplies the badges and forced posts. The second
        confirms the roster, counter and every other badge independently.
        """
        if not self._opening225 or not self.ledger.current or self._locks218:
            return None
        (old, first), epochs, room = self._opening225
        state, o = self._frame
        pending = old.status=="awaiting_confirmation"
        if pending:
            # Before StateTracker assigns a hand ID, require identical exposed cards
            # and forced posts in both observations. Never carry a previous hand's badge.
            if (not self._opening_hand or self.dealt!=SEATS or self._moves216(identities)
                    or first.status!="ok" or old.evidence!=first.frame_id
                    or _read(first,"surface")!="table" or _read(first,"hand.settlement_banner") is not False
                    or _read(first,"hand.squid_settlement_animation") or _read(first,"hand.external_transfers")
                    or _read(first,"squid.seat.1",BADGES["absent"])!="absent"
                    or not getattr(state,"hero_cards",None) or state.hero_to_act is not True
                    or sum(_read(first,f"seat.{s}.occupied") is None for s in SEATS)>1
                    or any(tuple(_read(x,f"hero.{j}") for j in (1,2))!=state.hero_cards
                           or _read(x,"hand.action_labels")!=(None,)*9
                           or _read(x,"pot.total")!=self.bb//2*(len(seats)+3) for x in (first,o))):
                return None
        elif (old.hand_id != state.hand_id or old.dealer != state.dealer
              or old.street != "preflop" or old.squid_remaining != left):
            return None
        if (room != identities.room or epochs != tuple(identities.occupant_generation)
                or state.street != "preflop"
                or first.source_id != o.source_id or first.calibration_id != o.calibration_id
                or first.frame_id == o.frame_id or not 0 < o.capture_ns-first.capture_ns < 2_000_000_000
                or _read(first,"squid.remaining",COUNTERS) != left
                or _read(o,"identity.room_change") or _read(first,"identity.room_change")
                or _opening(state if pending else old, first, self.bb//2, confirmed225=seats) != self.dealt
                or _opening(state, o, self.bb//2) != self.dealt):
            return None
        owners = set()
        for s, p in seats.items():
            k = f"squid.seat.{s}"
            v = _read(first,k)
            if (v not in BADGES or first.fields[k].reason not in BADGES[v]
                    or old.squid_owners and old.squid_owners[s-1] not in (None,v)
                    or state.squid_owners and state.squid_owners[s-1] not in (None,v)):
                return None
            if v == "present":
                owners.add(p)
        if owners - {seats[1]} != held:
            return None
        return (state.hand_id, tuple(seats.items()), frozenset(owners), left), first.frame_id, first.capture_ns

    def _away_holders245(self, state, o, ids, seats):
        """A visible badge outside this deal can only corroborate an existing owner."""
        prior = self.ledger.current
        away = {}
        for s in set(SEATS)-set(seats):
            key = f"squid.seat.{s}"
            if _read(o,key)!="present":
                continue
            token = self._token.get(s)
            proof = (state.hand_id, state.dealer, token, ids.room, o.source_id, o.calibration_id)
            not_dealt = _read(o,f"seat.{s}.not_dealt")
            locked = (self._not_dealt245.get(s)==proof and self.ledger.hand_id==state.hand_id
                      and not_dealt is None and f"seat.{s}.not_dealt" not in o.fields)
            if (not self.panel_names or not prior or prior.complete or prior.blocked
                    or self._gap or self._edited or self._corrections or not token
                    or ids.room_changed or s in self._moves216(ids)
                    or token[0]!=ids.occupant_generation[s] or token[1] not in prior.holders
                    or token[1] in seats.values()
                    or (self.ledger.seats.get(s)!=token[1] and token[1] not in prior.away)
                    or not (not_dealt is True or locked)
                    or _read(o,f"seat.{s}.bet")!=0 or _read(o,key,BADGES["present"])!="present"
                    or not state.squid_owners or state.squid_owners[s-1]!="present"):
                self._not_dealt245.pop(s,None)
                return None
            self._not_dealt245[s] = proof
            away[str(s)] = token[1]
        return away

    def _occupied245(self,s,state,o):
        if _read(o,f"seat.{s}.occupied") is True:
            return True
        anchor = self._anchor218
        return (s==1 and self.panel_names and state.hero_to_act is True and anchor
                and anchor["hand"]==state.hand_id and anchor["stamp"]<o.capture_ns
                and anchor["epochs"]==tuple(self._ids.occupant_generation)
                and anchor["room"]==self._ids.room and anchor["dealer"]==state.dealer
                and getattr(state,"seats",None) and state.seats[0] is True and getattr(state,"hero_cards",None)
                and dict(getattr(state,"sources219",())).get("seat.1.stack")
                and _read(o,"hero.to_act") is True and _read(o,"seat.1.occupied") is None
                and state.hero_cards==(_read(o,"hero.1"),_read(o,"hero.2")))

    def _observe_lineup(self, identities):
        state, o = self._frame
        if any(not self._occupied245(s,state,o)
               or _read(o, f"seat.{s}.not_dealt") is True for s in self.dealt):
            self._candidate = None
            return self._block("本手已有离座或遮挡，等待重新核对")
        try:
            seats = self._players(identities)
        except ValueError as exc:
            return self._block(str(exc))
        left = _read(o, "squid.remaining", COUNTERS)
        badges = {}
        for seat in self.dealt:
            k = f"squid.seat.{seat}"
            badge = _read(o, k)
            if badge in BADGES and o.fields[k].reason in BADGES[badge]:
                badges[seat] = badge
        self._sample = seats, badges, left
        self._away245 = self._away_holders245(state,o,identities,seats)
        if self._away245 is None:
            self._candidate = None
            return self._block("未发牌座位存在持鱼标志，请核对资格")
        # Retain late OCR as a suggestion until the roster is confirmed.
        if any(seats[s].startswith("id.") for s in self._corrections):
            return self._block("玩家更正后需人工核对本轮名单")
        self._locks218=self._reuse218(state,o,identities,seats,left,badges)
        if self._veto218:
            self._anchor218=None
            return self._block("原始鱼标或余数与持鱼账本冲突")
        if self._locks218:
            badges = {**badges, **{int(k):v for k,v in self._locks218["owners"].items()}}
            if left is None:
                left=self._locks218["remaining"]
        if (type(left) is not int or left < 1 or state.squid_remaining != left
                and not (self._locks218 and self._locks218["remaining"]==left)):
            return self._block("剩余鱿鱼读数待确认")
        missing = set(self.dealt) - badges.keys()
        held = {seats[s] for s, v in badges.items() if v == "present"}
        prior = self.ledger.current
        direct_key = (state.hand_id, tuple(seats.items()), frozenset(held - {seats.get(1)}), left)
        previous = self._covered
        self._covered = None
        if missing:
            raw = o.fields.get("squid.seat.1")
            if (missing != {1} or not raw or raw.value is not None or raw.reason != COVERED
                    or self._gap or state.hero_to_act is not True):
                return self._block("有未核实的在座鱼标")
            opening = self._covered225(identities, seats, left, held)
            if opening:
                self._candidate = opening
                held = set(opening[0][2])
            elif not prior:
                # One direct hero badge is mandatory at cold start. The
                # controls may already obscure it on the second dealt frame.
                self._covered = direct_key, o.frame_id, o.capture_ns
                if (self._blind_pair and not held and left == len(seats)-1
                        and (not state.squid_owners or state.squid_owners[0] in (None, "absent"))):
                    key = (state.hand_id, tuple(seats.items()), frozenset(), left)
                    self._candidate = key, *self._blind_pair
                pending = self._candidate
                if not pending or pending[0][:2] != direct_key[:2]:
                    return self._block("等待本手本方直接鱼标")
                if seats[1] in pending[0][2]:
                    held.add(seats[1])
                if pending[0] != (state.hand_id, tuple(seats.items()), frozenset(held), left):
                    self._candidate = None
                    return self._block("本手直接鱼标与读数冲突")
            elif (self._badge204 and self._badge204[4] == state.hand_id
                  and prior.remaining == 1 and seats.get(1) in prior.holders
                  and all(self.ledger.seats.get(s) == p for s, p in seats.items())):
                # The direct read and the covered frame are independent.
                # Ledger.observe still has the last word on every departure.
                held.add(seats[1])
                key = (state.hand_id, tuple(seats.items()), frozenset(held), left)
                self._candidate = key, self._badge204[2], self._badge204[3]
            else:
                if (self.ledger.hand_id != state.hand_id and
                        (prior.remaining <= 1 or not set(seats.values()) <= prior.players)):
                    return self._block("换轮或新玩家，需直读本方鱼标")
                absent_held = prior.holders - set(seats.values())
                delta = prior.total - len(absent_held) - len(held) - left
                if delta not in (0, 1):
                    return self._block("被遮挡的本方鱼标无法按账本核实")
                if delta:
                    held.add(seats[1])
        if any(state.squid_owners and state.squid_owners[s-1] not in (None, v)
               for s, v in badges.items()):
            return self._block("原始鱼标与当前读数冲突")
        if (self._restart and self._gap and self._opening_hand and self.dealt == SEATS
                and not missing and not held and left == 8 and not self._corrections):
            try:
                self.ledger.restart(state.hand_id, seats, self._restart)
            except ValueError:
                return self._block("独立新轮证据不完整")
            self._trail = self._restart = self._candidate = self._covered = None
            self._faces.clear()
            self._posts.clear()
            self._gap = False
            return self._result("verified", "新轮独立核对，前段断档未结")
        fresh = not held and left == len(seats) - 1
        reset = bool(prior and fresh and state.hand_id != self.ledger.hand_id
                     and (prior.complete or prior.holders or prior.away)
                     and (prior.total != left or prior.holders))
        if (reset and not prior.complete and prior.remaining > 1
                and not prior.holders & set(seats.values())
                and left == prior.remaining and set(seats.values()) == prior.seated - prior.holders):
            # All visible holders departed. A zero-badge table alone does
            # not close an unfinished round or erase their settlement.
            reset = False
        if not prior:
            if not fresh and not (len(seats) == 9 and left + len(held) == 8):
                return self._block("中途接入，需补充离座记录")
            if len(seats) < 9 and not self._opening_hand:
                return self._block("未见开轮，需补充离座记录")
        if reset and (missing or not self._opening_hand):
            return self._block("新轮须核实开局和全部鱼标")
        changed = self.ledger.hand_id != state.hand_id
        rebuild = None
        if (self.panel_names and self._gap and prior and changed and not reset
                and not self._edited and not prior.complete and not self._locks218
                and not missing and not self._corrections and not self._moves216(identities)):
            # A new snapshot accounts for all earlier participants, including
            # every departed winner. No awards or closing events are inferred.
            present = set(seats.values())
            away = prior.players - present
            winners = held | (prior.holders & away)
            if prior.holders <= winners and len(present | away)-1 == left + len(winners):
                trial = Round(present | away, winners, away, self.bb)
                if not trial.blocked and not trial.complete and trial.remaining == left:
                    rebuild = trial
        if prior and changed and not reset and not rebuild:
            newcomers = set(seats.values()) - prior.players
            gone = prior.players - set(seats.values())
            # A vacant slot can only be a newcomer when every absent player
            # already holds a fish, the joining seat is directly badge-free
            # and the whole prior lineup remains. Never drop the away assets.
            filled = (not missing and prior.away and prior.away <= prior.holders
                      and set(seats.values()) - newcomers == prior.seated
                      and not newcomers & held and held == prior.holders - prior.away
                      and left == prior.remaining + len(newcomers))
            if newcomers and gone and not filled and (
                    any(not p.startswith("id.") for p in newcomers)
                    or any(not p.startswith("id.") for p in gone)):
                return self._block("新人或原玩家返回待核实，请确认身份或补录本轮")
        if changed or self._gap or self._edited:
            key = (state.hand_id, tuple(seats.items()), frozenset(held), left)
            pending = self._candidate
            if not missing and not prior and previous and previous[0] == direct_key:
                pending = key, previous[1], previous[2]
            self._candidate = None if missing and not prior else (key, o.frame_id, o.capture_ns)
            if not (pending and key == pending[0] and o.frame_id != pending[1]
                    and 0 < o.capture_ns - pending[2] < 2_000_000_000):
                return self._block("等待第二帧独立确认")
        try:
            if rebuild:
                current = self.ledger.correct(state.hand_id, seats, rebuild,
                    f"断档后全员鱼标和余数复核 {pending[1]} / {o.frame_id}")
                self._restart = self._trail = self._candidate = self._covered = None
                self._faces.clear()
                self._posts.clear()
            else:
                current = self.ledger.observe(state.hand_id, seats, held, left, new_round=reset)
        except ValueError:
            return self._block("参轮变化、离座记录或剩余数量与账本不符")
        self._gap = self._edited = False
        self._dynamic = len(seats) != 9 or bool(current.away) or (self._dynamic and not reset)
        if current.complete or current.blocked:
            return self._block("轮末待重置" if current.complete else "多名无鱼玩家离座，暂停结算")
        return self._result("verified", "断档后当前账本已重建" if rebuild else "跨手账本已核对", hero=bool(missing))

    def folded_decision217(self, state, dealt, observation, folded):
        """Reuse a same-hand participant ledger for departed folded seats only.

        Reconcile against the betting prefix at decision time. Never transfer
        the former player's token to a new occupant or alter the next hand.
        """
        prior = self.ledger.current
        ids = self._ids
        if (not self.panel_names or not self._eligible or self._edited or self._gap
                or not self._frame or observation is not self._frame[1] or not ids
                or state.hand_id != self.hand_id or state.hand_id != self.ledger.hand_id
                or state.revision != self._frame[0].revision or state.evidence != observation.frame_id
                or not prior or prior.blocked or prior.complete
                or not folded or 1 in folded or not folded < set(dealt)
                or set(dealt) != set(self.ledger.seats) or tuple(sorted(dealt)) != self.dealt
                or self._veto218):
            return None
        seats = self.ledger.seats
        moves = self._moves216(ids)
        rows = self._rows(ids)
        left = _read(observation, "squid.remaining", COUNTERS)
        badges = {s: v for s in seats if (v:=_read(observation,f"squid.seat.{s}")) in BADGES
                  and observation.fields[f"squid.seat.{s}"].reason in BADGES[v]}
        locks = self.latest.get("locks218") or self._reuse218(state,observation,ids,seats,left,badges,folded)
        if self._veto218:
            return None
        if not (locks and locks["remaining"]==prior.remaining) and (
                state.squid_remaining!=prior.remaining or left!=prior.remaining):
            return None
        for s in set(dealt) - folded:
            player = seats[s]
            expected = "present" if player in prior.holders else "absent"
            if (self._token.get(s) != (ids.occupant_generation[s], player)
                    or s in moves or self._unavailable(rows[s-1])
                    or _read(observation, f"seat.{s}.occupied") is not True
                    or _read(observation, f"seat.{s}.not_dealt") is True
                    or not (locks and locks["owners"].get(str(s))==expected)
                    and (_read(observation, f"squid.seat.{s}", BADGES[expected]) != expected
                         or state.squid_owners[s-1] != expected)):
                return None
        if any(_read(observation, f"squid.seat.{s}") == "present" for s in SEATS if s not in seats):
            return None
        return dict(status="verified", detail="本手弃牌席沿用已核实的参轮记录",
                    hand_id=state.hand_id, frame_id=state.evidence,
                    capture_ns=observation.capture_ns, revision=state.revision,
                    round=prior.as_dict(), seats={str(s): p for s,p in seats.items()},
                    folded217=sorted(folded), hero_recovered=False, **({"locks218":locks} if locks else {}))

    def __call__(self, state, dealt, observation):
        """The final hand ledger, not mere occupancy, fixes the decision lineup."""
        if not self._frame or not observation or (
                observation is not self._frame[1] or state.hand_id != self.latest.get("hand_id")
                or state.evidence != self.latest.get("frame_id")
                or state.revision != self.latest.get("revision")):
            return dict(status="blocked", detail="本帧鱿鱼证据已过期")
        if not self._eligible:
            return dict(self.latest)
        if not self.dealt and len(dealt) >= 2 and len(set(dealt)) == len(dealt) and all(
                type(s) is int and s in SEATS for s in dealt) and state.dealer in dealt:
            self.dealt = tuple(sorted(dealt))
            self._observe_lineup(self._ids)
        if self.panel_names and tuple(sorted(dealt)) == self.dealt and (
                self._veto218 or self._locks218 or self.latest["status"]=="verified"):
            return dict(self.latest)
        if (not self._dynamic and not self._gap and not (
                self.ledger.current and self.ledger.hand_id != state.hand_id and self._sample
                and set(self._sample[0].values()) != self.ledger.current.seated)):
            # Preserve the established full-table and proven nine-round
            # eight-dealt paths. They still enforce their own stronger gates.
            if (len(dealt) == 9 and (not self.dealt or len(self.dealt) == 9)
                    or len(dealt) == 8 and any(
                    _read(observation, f"seat.{s}.not_dealt") is True
                    and _read(observation, f"squid.seat.{s}") == "present"
                    for s in set(SEATS)-set(dealt))):
                return dict(status="legacy")
        if tuple(sorted(dealt)) != self.dealt:
            return dict(status="blocked", detail="发牌名单与鱿鱼账本不符")
        return dict(self.latest)

    def screen(self):
        """Internal seat numbers. Never use the display caption to derive identity."""
        if self._sample is None:
            return None
        seats, badges, left = self._sample
        return dict(dealt=sorted(seats), holders=sorted(s for s, x in badges.items() if x == "present"),
                    unknown=sorted(seats.keys()-badges.keys()), remaining=left)

    def correct(self, holders, away_held, away_free, *, reason, new_round=False):
        """Explicit reconstruction. No ambiguous name is linked to a prior player."""
        if self._sample is None:
            raise ValueError("请等待当前发牌与座位核实")
        seats, badges, left = self._sample
        seats = {**seats, **self._corrections}
        if len(set(seats.values())) != len(seats):
            raise ValueError("参轮玩家身份重复，须先纠正昵称")
        holders = set(holders)
        if (any(type(s) is not int for s in holders) or not holders <= seats.keys()
                or any(type(n) is not int or not 0 <= n <= 10_000 for n in (away_held, away_free))
                or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("请核对持鱼座号、离座人数及原因")
        # Keep confirmed away identities if counts match; an explicit change
        # of count replaces that whole uncertain group with unlinked tokens.
        away = set()
        held = {seats[s] for s in holders}
        prior = self.ledger.current
        for kind, n in (("held", away_held), ("free", away_free)):
            old = set()
            if prior and not new_round:
                old = {p for p in prior.players - set(seats.values())
                       if (p in prior.holders) == (kind == "held")}
            group = old if len(old) == n else {f"manual.{kind}.{i}" for i in range(n)}
            away.update(group)
            if kind == "held":
                held.update(group)
        current = Round(set(seats.values()) | away, held, away, self.bb)
        if type(left) is int and left != current.remaining:
            raise ValueError("离座与持鱼信息不符合屏幕剩余数")
        self.ledger.correct(self.hand_id, seats, current, reason, new_round=new_round)
        self._anchor218 = self._locks218 = None
        for seat, player in seats.items():
            self._token[seat] = self._token[seat][0], player
        self._sample = seats, badges, left
        self._corrections.clear()
        self._dynamic = True
        self._edited = True
        self._candidate = None
        self._block("已补录，等待新画面复核")
        return current

    def _scope(self):
        if not self.room or not self.room[1]:
            raise ValueError("未确认房号，不能跨会话自动关联")
        return f"classic-squid/{self.room[1]}/{self.bb}"

    def save(self, path):
        if not self.ledger.current:
            raise ValueError("当前没有已核实的账本")
        ledger = self.ledger
        if self.panel_names:
            # Export corrected names without changing the live decision token.
            # Ambiguous names cannot authorize a later automatic restore.
            r = ledger.current
            names = {p: self._names216.get(p,p) for p in r.players}
            duplicates = {n for n in names.values() if list(names.values()).count(n)>1}
            mapping = {p: ("ambiguous."+p if n in duplicates else n) for p,n in names.items()}
            if any(p!=n for p,n in mapping.items()):
                ledger = Ledger.from_dict(ledger.as_dict())
                restored = Round(mapping.values(), [mapping[p] for p in r.holders],
                                 [mapping[p] for p in r.away], self.bb)
                ledger.correct(ledger.hand_id,{s:mapping[p] for s,p in ledger.seats.items()},
                               restored,"面板昵称更正，保留参轮与持鱼资格")
        ledger.save(path, self._scope())

    def restore(self, path):
        """Called only after the operator confirms this is still the same round."""
        stored = Ledger.load(path, self._scope())
        if not self._sample or not stored.current or stored.current.complete:
            raise ValueError("等待有效画面与未结算的存档")
        seats, badges, left = self._sample
        current = stored.current
        if (not all(p.startswith("id.") for p in current.players)
                or stored.seats != seats or set(badges) != set(seats)
                or {seats[s] for s in badges if badges[s] == "present"} != current.holders-current.away
                or current.remaining != left or current.bb != self.bb):
            raise ValueError("身份、座位或持鱼信息未核实，请手动补录")
        # New capture sessions can reuse hand identifiers. Start a new audit
        # segment instead of appending to a sealed historical log.
        recovered = Ledger(bb=self.bb)
        recovered.correct(self.hand_id, seats, current, "手动恢复并核对同轮存档")
        self.ledger = recovered
        self._anchor218 = self._locks218 = None
        self._dynamic = True
        self._edited = True
        self._candidate = None
        self._block("已恢复，等待新画面复核")
        return current

