"""Optional evidence for P(observed size band | raised, tier, situation).

Showdowns are selective. Evaluate on later, disjoint sources including the
raises with unknown cards, scoring each unknown at its worst possible tier.
No cross-player, cross-game or position fallback.
"""
from collections import Counter
from math import log

from .history.action_profiles import positions
from .history.raise_responses import bands, scan
from .history.response_models import training_allowed
from .offline_review.ranges import strength


def size_context(target, high, limit, pot, bb, raises, position, active, *, minimum=None):
    increase = min(target, limit) - high
    _, depth = bands(increase, pot, limit-high, bb)
    bucket = ("effective_all_in" if target >= limit else "up_to_pot" if increase <= pot
              else "up_to_double" if increase <= 2*pot else "over_double")
    return dict(position=position, active=active, role="reraise" if raises else "first",
                depth=depth, bucket=bucket, effective_target=min(target, limit),
                cap=limit, increase_pot=increase/pot, bb=bb,
                forced_size=limit <= (minimum if minimum is not None else high+bb))


def history_reader(db, game, cutoff, source):
    """One lazy lookup per pinned decision. scan validates action semantics,
    hand/source exclusions, corrected seat timing, game and historical cutoff.
    """
    raises = None
    sb, bb, _ = game

    def collect(player, reveals, *, observed_hands=None):
        nonlocal raises
        # This is an upper bound. No need to scan the ledger for a player
        # who cannot meet even the fitting sample requirement.
        shown = {(x["hand_id"], x["ordinal"]): tuple(x["cards"]) for x in reveals
                 if x["cards"] and any(e["kind"] == "raise" and e["ordinal"] == x["ordinal"]
                                       for e in x["actions"]["preflop"])}
        result = dict(revealed_raising_hands=len(shown), rows=[])
        if len(shown) < 12:
            return result
        if raises is None:
            # One event per raise, not one per subsequent responder.
            raises = {(r["hand_id"], r["raise_seq"]): r for r in
                      scan(None, game, cutoff, source, connection=db) if training_allowed(r)}
        increments = {}
        for (hand, _), row in sorted(raises.items()):
            if observed_hands is not None and hand not in observed_hands:
                continue
            last = increments.get(hand, bb)
            increments[hand] = max(last, row["increase"])
            roster = list(db.execute("""SELECT r.*,h.button_seat FROM roster r
                JOIN hands h ON h.id=r.hand_id WHERE hand_id=? AND r.dealt=1""", (hand,)))
            members = {r["ordinal"]: r for r in roster}
            actor = row["raiser"]
            if actor not in members or members[actor]["player_id"] != player:
                continue
            try:
                labels = positions(roster, roster[0]["button_seat"])
            except (TypeError, ValueError, KeyError):
                continue
            by_pos = {labels.get(o): r["stack_start"] for o, r in members.items()}
            position = labels.get(actor)
            caps = [by_pos.get(r.get("position")) for r in row["response_order"]]
            own = by_pos.get(position)
            if (len(by_pos) != len(members) or None in by_pos or not caps
                    or any(type(x) is not int for x in [own, *caps])):
                continue
            high = row["raise_to"] - row["increase"]
            limit = min(own, max(caps)) - sb
            if limit <= high + last:
                continue
            context = size_context(row["raise_to"], high, limit, row["pot_before"], bb,
                                   row["raise_number"] != "first", position, row["raise_active"])
            cards = shown.get((hand, actor))
            reviewed = db.execute("""SELECT max(julianday(created_utc)) FROM audits
                WHERE hand_id=? AND code='opponent_reveal_reviewed'
                AND json_extract(details_json,'$.ordinal')=? AND julianday(created_utc)<julianday(?)""",
                (hand, actor, cutoff)).fetchone()[0] if cards else None
            result["rows"].append(dict(context, hand=hand, source=row["source_sha256"],
                                       at=row["as_of_julian"], ready=reviewed or row["as_of_julian"],
                                       tier=strength(cards, ()) if cards else None))
        return result
    return collect


def fit_size(context, history):
    """Compare a shrunk binary size likelihood with a tier-independent rate.

    Training requires 12 known hands. Keep the latest quarter (at least five)
    for validation and remove every source overlapping the holdout from fit.
    Never refit on validation. Limit the relative effect on either outcome.
    """
    report = dict(context, status="no_profile", revealed_raising_hands=0, matched_hands=0)
    if context["forced_size"]:
        return None, dict(report, status="no_size_choice")
    if not history:
        return None, report
    fields = ("position", "active", "bb", "depth", "role")
    rows = [r for r in history["rows"] if all(r[k] == context[k] for k in fields)]
    counts = Counter(r["hand"] for r in rows)
    rows = sorted((r for r in rows if counts[r["hand"]] == 1), key=lambda r: r["at"])
    report.update(status="insufficient_evidence", revealed_raising_hands=history["revealed_raising_hands"],
                  matched_hands=len(rows))
    if len(rows) < 17:
        return None, report
    cutoff = rows[-max(5, len(rows)//4)]["at"]
    held = [r for r in rows if r["at"] >= cutoff]
    sources = {r["source"] for r in held}
    train = [r for r in rows if r["at"] < cutoff and r.get("ready", r["at"]) < cutoff
             and r["source"] not in sources]
    known = [r for r in train if r["tier"] is not None]
    report.update(train_hands=len(train), known_train=len(known), validation_hands=len(held),
                  unknown_validation=sum(r["tier"] is None for r in held))
    if len(known) < 12:
        return None, report

    def selected(r):
        return r["bucket"] == context["bucket"]

    if not all({selected(r) for r in group} == {True, False} for group in (known, held)):
        report.update(status="no_size_contrast")
        return None, report
    pooled = (sum(map(selected, train)) + 1)/(len(train) + 2)
    limit = .25*min(pooled, 1-pooled)
    probs = []
    for tier in range(3):
        subset = [r for r in known if r["tier"] == tier]
        rate = (sum(map(selected, subset)) + 24*pooled)/(len(subset) + 24)
        probs.append(max(pooled-limit, min(pooled+limit, rate)))
    gain = 0.
    for r in held:
        candidates = probs if r["tier"] is None else [probs[r["tier"]]]
        gain += min(log(p/pooled if selected(r) else (1-p)/(1-pooled)) for p in candidates)
    report.update(worst_case_log_gain=gain, status="holdout_failed")
    if gain <= 1e-8:
        return None, report
    ratios = [p/pooled for p in probs]
    report.update(status="validated", ratios=ratios, training_ids=[r["hand"] for r in train],
                  holdout_ids=[r["hand"] for r in held])
    return ratios, report


def diagnostic(plan, rows, level):
    """Contrast the solved action with the hand-class prior, never override it."""
    result = dict(plan["price76"], prior_class=plan["class"], prior_mass=plan["mass"],
                  route=plan["route"], prior_disagreement=None)
    if level != "B":
        return result
    lead = max(rows, key=lambda r: (r["policy_weight"], r["stress_min"], r["total_ev"],
                                   r["action"] == "CHECK"))
    kind = ("fold" if lead["action"] == "FOLD" else
            "raise" if lead["target"] > plan["call_to"] else "passive")
    maximum = max(plan["mass"].values())
    result.update(selected=[lead["action"], lead["target"]], selected_category=kind,
                  prior_disagreement=plan["mass"][kind] < maximum-1e-8)
    return result
