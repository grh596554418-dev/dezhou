"""Conservative nine-seat squid badge recovery. Never rewrite observation fields."""
from dataclasses import asdict


SEATS = tuple(range(1, 10))
COUNTERS = {"squid_icon_contrast_digit", "pink_counter_digit", "counter_template"}
BADGES = {"present": {"exposed_squid_head", "visible_bottom_avatar_badge", "badge_match"},
          "absent": {"clear_exposed_squid_area", "visible_bottom_avatar_badge", "clear_badge_area"}}
COVERED = {"bottom_badge_covered_by_controls", "exposed_squid_area_unconfirmed", "badge_unconfirmed"}


def _value(field):
    return field.value if field is not None and .78 <= field.confidence <= 1 else None


def _opening(value, button, ante):
    """Require the actual forced posts and a uniquely checked preflop balance."""
    if any(value(f"board.{i}") is not False for i in range(1, 6)):
        return None
    sb = (button-2) % 9 + 1
    bb = (sb-2) % 9 + 1
    wagers = tuple(value(f"seat.{s}.bet") for s in SEATS)
    total, collected = value("pot.total"), value("pot.collected")
    if not all(type(n) is int for n in (total, collected, *wagers)):
        return None
    for unit in (2, 3):
        if ante is not None and (type(ante) is not int or ante != unit):
            continue
        if (collected != 9*unit or total != collected+sum(wagers)
                or wagers[sb-1] != unit or wagers[bb-1] != 2*unit):
            continue
        labels = value("hand.action_labels")
        if all(wagers[s-1] == 0 for s in SEATS if s not in (sb, bb)):
            if labels is None or (isinstance(labels, (tuple, list)) and len(labels) == 9
                                  and all(label in (None, "fold") for label in labels)):
                return unit
            continue

        # Only the first pass to a non-blind hero. Each predecessor must have
        # an explicit fold or full call, with all later seats still unacted.
        price = max(wagers) - wagers[0]
        if (1 in (sb, bb) or value("hero.to_act") is not True or type(price) is not int
                or price != 2*unit or not isinstance(labels, (tuple, list)) or len(labels) != 9):
            continue
        order = tuple((bb-1-offset) % 9 + 1 for offset in range(1, 10))
        before = order[:order.index(1)]
        if any(labels[s-1] is not None for s in SEATS if s not in before):
            continue
        if any((labels[s-1], wagers[s-1]) not in (("fold", 0), ("call", 2*unit)) for s in before):
            continue
        if all(wagers[s-1] == 0 for s in SEATS if s not in (*before, sb, bb)):
            return unit
    return None


def _adjacent(first, second, source):
    prefix = f"{source}:"
    if not all(isinstance(h, str) and h.startswith(prefix) and h[len(prefix):].isdecimal()
               and len(h) <= len(prefix)+12 for h in (first, second)):
        return False
    return int(second[len(prefix):]) == int(first[len(prefix):])+1


def _lineup(observation, table, value):
    # A synthetic capture ID or locked panel name cannot establish continuity.
    names = tuple(value(f"seat.{s}.name") for s in SEATS)
    identity_room = value("identity.table_id")
    room = value("table_id") or identity_room
    if (isinstance(room, str) and room and not room.startswith("capture:")
            and table in (None, room) and identity_room in (None, room)
            and all(isinstance(n, str) and n.strip() for n in names) and len(set(names)) == 9):
        return observation.source_id, observation.calibration_id, room, names
    return None


def _blocked(observation, value):
    if (observation.status != "ok" or value("surface") != "table"
            or value("identity.room_change") is True):
        return "table_or_hand_unconfirmed"
    if (value("hand.settlement_banner") or value("hand.squid_settlement_animation")
            or value("hand.external_transfers")):
        return "settlement"
    count = value("squid.remaining")
    if (type(count) is not int or not 1 <= count <= 8
            or observation.fields["squid.remaining"].reason not in COUNTERS):
        return "counter_unconfirmed"
    button = value("dealer")
    if type(button) is not int or button not in SEATS:
        return "button_unconfirmed"
    if any(value(f"seat.{s}.occupied") is not True or
           getattr(observation.fields.get(f"seat.{s}.not_dealt"), "value", None) is True
           for s in SEATS):
        return "nine_seats_unconfirmed"
    return None


class SquidEvidence:
    """Only fully visible, consistent badge sets can seed later observations."""

    def __init__(self, ttl_ns=2_000_000_000):
        self.ttl_ns = min(ttl_ns, 2_000_000_000)
        self.clear()

    def clear(self):
        self.anchor = None
        self.last = None

    def pending(self, observation, table):
        """An unconfirmed transition may invalidate history but never supply evidence."""
        prior = self.anchor
        if prior is None:
            return False

        def value(key):
            return _value(observation.fields.get(key))

        stamp = observation.capture_ns
        valid = (not _blocked(observation, value) and observation.frame_id != prior["last_frame"]
                 and 0 < stamp-self.last < self.ttl_ns and stamp-prior["stamp"] <= 12_000_000_000
                 and _lineup(observation, table, value) == prior["key"]
                 and value("squid.remaining") == prior["remaining"])
        button = value("dealer")
        if valid and button != prior["button"]:
            unit = _opening(value, button, prior["ante"])
            valid = (not prior["crossed"] and prior["remaining"] >= 2
                     and button == (prior["button"]-2) % 9 + 1
                     and unit is not None and value("pot.total") == 12*unit)
        if valid:
            for s, owner in enumerate(prior["owners"], 1):
                field = observation.fields.get(f"squid.seat.{s}")
                if field and field.value is None and field.reason in COVERED:
                    continue
                if _value(field) != owner or field.reason not in BADGES[owner]:
                    valid = False
                    break
        if not valid:
            self.clear()
        return valid

    def update(self, observation, table, hand, *, dealt=None, ante=None):
        """Return accepted owners plus evidence. Pass dealt only from a verified hand ledger."""
        fields = observation.fields

        def value(key):
            return _value(fields.get(key))

        counter = fields.get("squid.remaining")
        remaining = _value(counter)
        badges = tuple(fields.get(f"squid.seat.{s}") for s in SEATS)
        owners = tuple(_value(field) for field in badges)
        frame, stamp = observation.frame_id, observation.capture_ns
        audit = dict(frame=frame, hand=hand, remaining=remaining, owners=owners,
                     recoveries=[], dealt_basis=None, counter=asdict(counter) if counter else None)
        prior, last = self.anchor, self.last
        self.clear()

        def finish(reason):
            audit["reason"] = reason
            return audit

        blocked = _blocked(observation, value)
        if blocked or not hand:
            return finish(blocked or "table_or_hand_unconfirmed")
        button = value("dealer")

        opening = _opening(value, button, ante)
        limped = opening is not None and value("pot.total") > 12*opening
        if dealt is not None:
            try:
                seats = tuple(dealt)
            except TypeError:
                return finish("dealt_not_nine")
            if not (len(seats) == 9 and all(type(s) is int for s in seats) and set(seats) == set(SEATS)):
                return finish("dealt_not_nine")
            audit["dealt_basis"] = "verified_dealt"
        elif opening is not None:
            audit["dealt_basis"] = "nine_antes_blinds_and_calls" if limped else "nine_antes_and_blinds"
        if opening is not None:
            audit["opening_ante"] = opening
            audit["opening"] = dict(dealer=button, collected=value("pot.collected"), total=value("pot.total"),
                                    wagers=tuple(value(f"seat.{s}.bet") for s in SEATS))
            if limped:
                audit["opening"].update(labels=value("hand.action_labels"), call_cost=2*opening)

        key = _lineup(observation, table, value)
        continuous = bool(prior and key and prior["key"] == key and frame != prior["last_frame"]
                          and 0 < stamp-last < self.ttl_ns and stamp-prior["stamp"] <= 12_000_000_000
                          and prior["remaining"] == remaining
                          and (not (opening or ante) or prior["ante"] in (None, opening or ante)))
        same = continuous and hand == prior["hand"] and button == prior["button"]
        # At most one award occurs between two adjacent hands. With >=2 left
        # a settlement and restart cannot have produced this unchanged counter.
        adjacent = (continuous and not prior["crossed"] and remaining >= 2 and opening is not None and not limped
                    and _adjacent(prior["hand"], hand, observation.source_id)
                    and button == (prior["button"]-2) % 9 + 1
                    and prior["ante"] in (None, opening))
        if not audit["dealt_basis"]:
            if not same:
                return finish("nine_dealt_unconfirmed")
            audit.update(dealt_basis="same_hand_verified_dealt", dealt_frame=prior["frame"])

        covered = []
        for seat, (field, owner) in enumerate(zip(badges, owners), 1):
            if field is None:
                return finish("missing_badge_field")
            if field.value is None and field.reason in COVERED:
                covered.append(seat)
            elif owner not in ("present", "absent") or field.reason not in BADGES[owner]:
                return finish("badge_not_direct")
        visible = tuple(s for s in SEATS if owners[s-1] == "present")
        delta = 8 - remaining - len(visible)
        audit.update(visible_holders=visible, covered=tuple(covered))
        if not 0 <= delta <= len(covered):
            return finish("counter_badge_conflict")
        if (same or adjacent) and any(v is not None and v != old for v, old in zip(owners, prior["owners"])):
            return finish("holder_conflict")
        if not covered:
            if key:
                self.anchor = dict(key=key, frame=frame, stamp=stamp, hand=hand, button=button,
                                   last_frame=frame, crossed=False, owners=owners, remaining=remaining,
                                   ante=opening or ante or (prior["ante"] if same else None))
                self.last = stamp
            return finish("all_visible")

        current = list(owners)
        evidence_frame = frame
        if len(covered) == 1:
            reason = "one_obscured_conservation"
            current[covered[0]-1] = "present" if delta else "absent"
        elif same or adjacent:
            reason = "adjacent_hand_no_rollover" if adjacent or prior["crossed"] else "same_hand_direct"
            evidence_frame = prior["frame"]
            current = list(prior["owners"])
        else:
            return finish("multiple_obscured_without_continuity")
        if current.count("present") + remaining != 8:
            return finish("counter_badge_conflict")
        if same or adjacent:
            # Carry the original direct frame and timestamp, never the recovered values.
            self.anchor = dict(prior, hand=hand, button=button, last_frame=frame,
                               crossed=prior["crossed"] or adjacent)
            self.last = stamp
        audit["owners"] = tuple(current)
        audit["recoveries"] = [dict(seat=s, value=current[s-1], reason=reason,
                                    source_frame=evidence_frame, raw=asdict(badges[s-1])) for s in covered]
        return finish(reason)
