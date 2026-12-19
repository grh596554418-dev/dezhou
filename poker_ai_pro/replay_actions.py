"""Assemble frame-backed actions from sampled replay rows."""

from collections import Counter
from itertools import groupby

from .seat_rules import after, blind_seats, CLOCKWISE_SEATS


MONEY_ACTIONS = {"bet", "raise", "call"}


def _all_in_debit243(previous, row, seat, delta):
    """The all-in plaque replaces the direct stack reading, never the old debit proof."""
    return (seat in row.get("all_in220", ()) and seat not in previous.get("all_in220", ())
            and seat not in row.get("folded217", ()) and not row.get("exclude230")
            and not previous.get("exclude230") and row.get("direct209")
            and row["direct209"][seat-1] is None and previous.get("direct209")
            and previous["direct209"][seat-1] == delta
            and row.get("stack_candidates") and row["stack_candidates"][seat-1] == 0
            and row["frame"] == previous["frame"] + 1
            and row.get("collected") is not None and row["collected"] == previous.get("collected")
            and all(row.get(key) is not None and row[key] == previous.get(key)
                    for key in ("board", "street", "epochs230", "identity230"))
            and 0 < row.get("capture_ns", 0) - previous.get("capture_ns", 0)
            <= min(row.get("ttl_ns", 0), previous.get("ttl_ns", 0)))


def attach_wagers(events, latest, folded, previous, row, onsets, *, recover_unlabeled=False):
    before, current = previous["contributions"], row["contributions"]
    deltas = [new-old for old, new in zip(before, current)]
    if any(before) and not any(current) and row["pot"] > previous["pot"]:
        # At collection the table can clear both wagers before displaying the call.
        behind = [s for s in range(1, 10) if s not in folded and before[s-1] < max(before)]
        if len(behind) == 1 and row["frame"]-previous["frame"] <= 8:
            seat = behind[0]
            old = (previous.get("stack_candidates") or (None,)*9)[seat-1]
            new = (row.get("stack_candidates") or (None,)*9)[seat-1]
            delta = max(before)-before[seat-1]
            event = latest.get(seat, {})
            if ((event.get("kind") != "call" or event.get("amount") is not None)
                    and old is not None and new is not None and old-new == delta == row["pot"]-previous["pot"]):
                event = dict(frame=row["frame"], seat=seat, street=row["street"], kind="call",
                             amount=delta, street_total=max(before), basis="call_at_collection",
                             prior_money_frame=previous["frame"], money_frame=row["frame"])
                latest[seat] = event
                events.append(event)
        for seat, event in latest.items():
            delta = max(before)-before[seat-1]
            if (seat in folded or event["kind"] != "call" or event["amount"] is not None
                    or row["frame"]-event["frame"] > 8 or delta != row["pot"]-previous["pot"]):
                continue
            old = (previous.get("stack_candidates") or (None,)*9)[seat-1]
            new = (row.get("stack_candidates") or (None,)*9)[seat-1]
            if old is not None and new is not None and old-new == delta:
                event.update(amount=delta, street_total=max(before), basis="call_at_collection",
                             prior_money_frame=previous["frame"], money_frame=row["frame"])
        return
    if min(deltas) < 0 or row["pot"]-previous["pot"] != sum(deltas):
        return
    changed=[seat for seat,delta in enumerate(deltas,1) if delta>0]
    old_stacks=previous.get("stack_candidates") or (None,)*9
    new_stacks=row.get("stack_candidates") or (None,)*9
    movers=[latest.get(seat) for seat in changed]
    chronological = (len(movers)>1 and all(event and event.get("amount") is None for event in movers)
                     and len({event["frame"] for event in movers})==len(movers)
                     and all(old_stacks[seat-1] is not None and new_stacks[seat-1] is not None
                             and old_stacks[seat-1]-new_stacks[seat-1]==deltas[seat-1]
                             for seat in changed))
    if chronological and recover_unlabeled:
        ordered=sorted(movers,key=lambda event:event["frame"])
        if (ordered[-1]["kind"]=="raise" and current[ordered[-1]["seat"]-1]>max(before)
                and all(event["kind"]=="call" and current[event["seat"]-1]==max(before)
                        for event in ordered[:-1])):
            for event in ordered:
                seat=event["seat"]
                event.update(amount=current[seat-1] if event["kind"]=="raise" else deltas[seat-1],
                             street_total=current[seat-1],money_frame=row["frame"],
                             prior_money_frame=previous["frame"],basis="ordered_call_raise_stack_and_pot")
            return
    for seat, delta in enumerate(deltas, 1):
        event = latest.get(seat)
        if delta <= 0 or seat in folded:
            continue
        # A prior check or paid action closes only that action. A later
        # debit can be a separate response, even when its label is missing.
        # Live rows retain direct chip evidence independent of supplements.
        all_in = recover_unlabeled and _all_in_debit243(previous, row, seat, delta)
        again = (event and event.get("amount") is not None and event["frame"] <= previous["frame"]
                 and event["kind"] in MONEY_ACTIONS | {"check"}
                 and seat not in row.get("folded217",()) and seat not in previous.get("all_in220",())
                 and row["frame"] == previous["frame"]+1
                 and row.get("collected") is not None and row["collected"] == previous.get("collected")
                 and previous.get("direct209") and row.get("direct209")
                 and (all_in or (type(previous["direct209"][seat-1]) is int and type(row["direct209"][seat-1]) is int
                 and previous["direct209"][seat-1]-row["direct209"][seat-1] == delta)))
        if (not event or again) and recover_unlabeled and delta==sum(deltas) and not row["action_labels"][seat-1]:
            old = (previous.get("stack_candidates") or (None,)*9)[seat-1]
            new = (row.get("stack_candidates") or (None,)*9)[seat-1]
            total = current[seat-1]
            high = max(before)
            if old is not None and new is not None and old-new==delta and total>=high:
                kind = ("bet" if high==0 else "raise") if total>high else "call"
                event = dict(frame=row["frame"], seat=seat, street=row["street"], kind=kind,
                             amount=total if kind=="raise" else delta, street_total=total,
                             prior_money_frame=previous["frame"], money_frame=row["frame"],
                             basis="all_in_debit243" if all_in else
                                   "repeat_wager_matches_stack227" if again else "sole_wager_matches_pot_and_stack")
                events.append(event)
                latest[seat] = event
            continue
        if not event:
            continue
        kind = event["kind"]
        total = current[seat-1]
        if kind not in MONEY_ACTIONS:
            continue
        if event["amount"] is not None:
            # The same call ribbon may remain visible through a second decision.
            if kind != "call" or total != max(before):
                continue
            if delta != sum(deltas):
                old = (previous.get("stack_candidates") or (None,)*9)[seat-1]
                new = (row.get("stack_candidates") or (None,)*9)[seat-1]
                if (old is None or new is None or old-new != delta or
                        any(latest.get(s, {}).get("kind") != "call" or current[s-1] != total
                            for s, increase in enumerate(deltas, 1) if increase)):
                    continue
            onset = onsets.get((seat, kind), event["frame"])
            frame = onset if event["frame"] < onset and row["frame"] - onset <= 5 else row["frame"]
            event = dict(frame=frame, street=row["street"], seat=seat, kind="call",
                         basis="matched_outstanding_wager", prior_money_frame=previous["frame"])
            events.append(event)
            latest[seat] = event
        elif (kind == "call" and total != max(current)
              or kind == "raise" and total <= max(before)
              or kind == "bet" and max(before) != 0):
            continue
        elif row["action_labels"][seat-1] != kind:
            # The ribbon can clear between samples while the chips and stack refresh.
            old_stack = (previous.get("stack_candidates") or (None,)*9)[seat-1]
            new_stack = (row.get("stack_candidates") or (None,)*9)[seat-1]
            if not (kind == "call" and (previous["action_labels"][seat-1] == kind
                    or row["frame"] - event["frame"] <= 4)
                    and row["action_labels"][seat-1] is None
                    and total == max(before) and old_stack is not None and new_stack is not None
                    and old_stack - new_stack == delta):
                continue
            event["prior_money_frame"] = previous["frame"]
        event.update(amount=total if kind == "raise" else delta,
                     street_total=total, money_frame=row["frame"])
        recovered = row.get("recovered_wagers", {})
        if basis := recovered.get(seat, recovered.get(str(seat))):
            event.update(basis=basis, prior_money_frame=previous["frame"])


def closing_showdown_check(rows, events, dealer):
    """Infer the last check only across a level, heads-up river ending in a visible muck."""
    river = [event for event in events if event["street"] == "river"]
    if len(river) != 1 or river[0]["kind"] != "check":
        return None
    first = river[0]
    tail = [row for row in rows if row["street"] == "river" and row["frame"] >= first["frame"]]
    if not tail:
        return None
    opening = tail[0]
    live = [seat for seat, label in enumerate(opening["action_labels"], 1) if label != "fold"]
    if len(live) != 2 or len(opening.get("board") or ()) != 5:
        return None
    actor, closer = after(dealer, live)
    if actor != first["seat"] or not opening.get("pot") or not opening.get("stack_candidates"):
        return None
    balances = tuple(opening["stack_candidates"][seat-1] for seat in (actor, closer))
    if any(value is None or value <= 0 for value in balances):
        return None
    reveal_frame = None
    for row in tail:
        if (row.get("board") != opening["board"] or row.get("pot") != opening["pot"]
                or not row.get("stack_candidates")
                or tuple(row["contributions"] or ()) != (0,)*9):
            return None
        stacks = tuple(row["stack_candidates"][seat-1] for seat in (actor, closer))
        if any(value is not None and value != before for value, before in zip(stacks, balances)):
            return None
        cues = row.get("showdown_seats")
        if (not cues or cues[actor-1] != "two_faces" or stacks != balances
                or row["frame"] <= first["frame"]):
            continue
        if reveal_frame is None:
            reveal_frame = row["frame"]
        if cues[closer-1] == "muck" and row["frame"] > first["frame"]:
            return dict(frame=row["frame"], street="river", seat=closer, kind="check", amount=0,
                        basis="inferred_check_before_showdown_muck", after_check_frame=first["frame"],
                        reveal_frame=reveal_frame, pot=row["pot"], checking_seat=actor,
                        checking_stack=balances[0], closing_stack=balances[1])
    return None


def observed_route(rows, dealer, *, recover_unlabeled=False, dealt=CLOCKWISE_SEATS):
    """Keep simultaneous first sightings tied. Money is attached at its own evidence frame."""
    events = []
    folded = set()
    street = None
    previous_money = None
    lingering = {}
    last_label_event = {}
    previous_labels = (None,)*9
    onsets = {}
    for row in rows:
        labels = row.get("action_labels")
        if labels is None:
            continue
        frame = row["frame"]
        wagers = row["contributions"]
        if street != row["street"]:
            if street is None:
                # Text already present on entering a clip has no observed onset.
                previous_labels = labels
                folded.update(seat for seat, kind in enumerate(labels, 1) if kind == "fold")
            lingering = {seat: kind for seat, kind in enumerate(previous_labels, 1) if kind}
            street = row["street"]
            previous_money = None
            last_label_event.clear()
            onsets.clear()
        if not events and street == "preflop" and wagers and not any(labels) and dealer in dealt:
            sb, bb = blind_seats(dealer,dealt)
            if (sum(value > 0 for value in wagers) == 2 and wagers[sb-1] > 0
                    and wagers[bb-1] == 2*wagers[sb-1]):
                for seat in (sb, bb):
                    events.append(dict(frame=frame, street=street, seat=seat, kind="blind",
                                       amount=wagers[seat-1], basis="button_and_posted_blinds",
                                       money_frame=frame))
        for seat, kind in enumerate(labels, 1):
            if seat in lingering:
                if lingering[seat] == kind:
                    continue
                del lingering[seat]
            if not kind or seat in folded:
                continue
            if kind != previous_labels[seat-1]:
                onsets[seat, kind] = frame
            prior = last_label_event.get(seat)
            if prior and prior["kind"] == kind:
                continue
            if kind == "fold":
                folded.add(seat)
            event = dict(frame=frame, street=street, seat=seat, kind=kind, basis="action_text",
                         amount=None if kind in MONEY_ACTIONS else 0)
            last_label_event[seat] = event
            events.append(event)
        if wagers is not None:
            if previous_money is not None:
                attach_wagers(events, last_label_event, folded, previous_money, row, onsets,
                              recover_unlabeled=recover_unlabeled)
            previous_money = row
        previous_labels = labels
    closing = closing_showdown_check(rows, events, dealer)
    if closing is not None:
        events.append(closing)
    events.sort(key=lambda e: e["frame"])
    frames = Counter(e["frame"] for e in events if e["kind"] != "blind")
    ties = {f for f, count in frames.items() if count > 1}
    for row in rows:
        if "occlusion_start" not in row or row["frame"] not in ties:
            continue
        group = [e for e in events if e["frame"] == row["frame"]]
        prior = [e for e in events if e["frame"] < row["frame"]]
        live = set(dealt) - {e["seat"] for e in prior if e["kind"] == "fold"}
        order = after(prior[-1]["seat"], live)[:len(group)] if prior else []
        if (set(order) == {e["seat"] for e in group}
                and all(e["kind"] in ("call", "fold") and e["amount"] is not None for e in group)):
            idx = events.index(group[0])
            events[idx:idx+len(group)] = sorted(group, key=lambda e: order.index(e["seat"]))
            for e in group:
                e.update(basis="inferred_order_across_occlusion", prior_money_frame=row["occlusion_start"])
            ties.remove(row["frame"])
    return {"actions": events, "unordered_frames": sorted(ties)}


def compare_route(route, expected):
    """Compare independent sightings with reviewed actions, allowing gaps and frame ties."""
    cursor = 0
    observed = route["actions"]
    for frame, group in groupby(observed, key=lambda event: event["frame"]):
        matched = set()
        for event in group:
            for index in range(cursor, len(expected)):
                action = expected[index]
                if (index not in matched and action["street"] == event["street"]
                        and action["player"] == event["seat"] and action["kind"] == event["kind"]
                        and event["amount"] in (None, action["raw_amount"])):
                    matched.add(index)
                    if frame not in route["unordered_frames"]:
                        cursor = index+1
                    break
            else:
                return "conflict"
        cursor = max(matched)+1
    if len(observed) != len(expected) or any(e["amount"] is None for e in observed):
        return "incomplete"
    return "order_unresolved" if route["unordered_frames"] else "exact"


def action_frames(route):
    return {event[key] for event in route["actions"]
            for key in ("frame", "prior_money_frame", "money_frame", "after_check_frame", "reveal_frame") if key in event}
