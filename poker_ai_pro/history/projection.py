"""The preflop opportunity denominator is derived from a closed action line."""


def opportunities(roster, events, small, big):
    preflop = [event for event in events if event["street"] == "preflop"]
    if len(roster) < 2 or not preflop or small is None or big is None:
        return (), "missing_preflop_context"
    if events[:len(preflop)] != preflop:
        return (), "preflop_order_incomplete"
    if any(event["player"] not in roster or event["provenance"] != "imported" for event in preflop):
        return (), "preflop_actor_or_provenance_unknown"
    blinds = [(event["player"], event["raw_amount"]) for event in preflop if event["kind"] == "blind"]
    if len(blinds) != 2 or blinds[0][0] == blinds[1][0] or [amount for _, amount in blinds] != [small, big]:
        return (), "blinds_unconfirmed"

    active = set(roster)
    pending = active.copy()
    stats = {}
    acted = False
    raised = False
    for event in preflop:
        kind, player = event["kind"], event["player"]
        if kind == "blind" and not acted:
            continue
        acted = True
        if kind not in {"fold", "check", "call", "raise"}:
            return (), "unsupported_or_ambiguous_preflop_action"
        if player not in pending or len(active) < 2 or kind == "check" and raised:
            return (), "preflop_order_incomplete"
        if kind in {"call", "raise"} and (type(event["raw_amount"]) is not int or event["raw_amount"] <= 0):
            return (), "missing_preflop_wager"
        vpip, pfr = stats.get(player, (0, 0))
        stats[player] = (int(vpip or kind in {"call", "raise"}), int(pfr or kind == "raise"))
        if kind == "fold":
            active.remove(player)
        elif kind == "raise":
            raised = True
            pending = active.copy()
        pending.remove(player)
    if not acted or pending and len(active) > 1:
        return (), "preflop_not_closed"
    # A walk winner without a voluntary decision contributes no opportunity.
    return [(player, vpip, pfr) for player, (vpip, pfr) in sorted(stats.items())], None


def store_opportunities(db, hand_id, rows):
    db.executemany(
        "INSERT INTO preflop_opportunities(hand_id,roster_ordinal,vpip,pfr) VALUES(?,?,?,?)",
        ((hand_id, *row) for row in rows),
    )
