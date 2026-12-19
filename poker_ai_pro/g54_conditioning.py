"""Causal player evidence and range conditioning for the G5.4 boundary."""
from contextlib import closing, nullcontext
from fractions import Fraction
import sqlite3

from .g54.exploit import stationary_model, holdout
from .history.action_profiles import report
from .history.store import connect
from .live_profiles import LiveProfile, action_context, live_adjustments, reviewed_profile
from .offline_review.ranges import BOARD_COUNT, LIKELIHOODS, RouteAction, likelihood, strength


class HandProfileSnapshot:
    # A private committed image allows imports to continue during a hand.
    def __init__(self):
        self.key = self.db = self.cutoff = self.version = None

    def pin(self, path, key, cutoff):
        if self.key != key:
            with closing(connect(path, read_only=True)) as source:
                view = sqlite3.connect(":memory:")
                view.row_factory = sqlite3.Row
                try:
                    source.backup(view)
                    # A sealed MP4 and its live stream are one source for replay exclusion.
                    if isinstance(key,tuple) and key and isinstance(key[0],str) and len(key[0])==64:
                        aliases=view.execute("""SELECT json_extract(details_json,'$.session_sha256')
                            FROM audits WHERE code='reconciliation145'
                            AND json_extract(details_json,'$.video_sha256')=?""",(key[0],)).fetchall()
                        for alias, in aliases:
                            view.execute("""UPDATE hands SET review_status='pending' WHERE source_id
                                 IN (SELECT id FROM sources WHERE sha256=?)""",(alias,))
                        view.commit()
                    version = tuple(view.execute("SELECT count(*), COALESCE(max(id),0) FROM audits").fetchone())
                except BaseException:
                    view.close()
                    raise
            if self.db is not None:
                self.db.close()
            self.db, self.key, self.cutoff, self.version = view, key, cutoff, version
        return self

    def metadata(self):
        return dict(cutoff=self.cutoff,audit_revision=list(self.version))


def history_by_id(path, player_ids, game, cutoff, source, *, connection=None, sizing76=False):
    result = {}
    try:
        with (nullcontext(connection) if connection is not None else closing(connect(path, read_only=True))) as db:
            if sizing76:
                from .sizing76 import history_reader
                read_sizes = history_reader(db, game, cutoff, source)
            for player in player_ids:
                identity = db.execute("SELECT canonical_name FROM players WHERE id=? AND platform='wepoker'",
                                      (player,)).fetchone()
                if identity is None:
                    result[player] = {"status": "PLAYER_ID_NOT_FOUND"}
                    continue
                try:
                    group = next(report(db, "wepoker", player=player, game=game, details=True,
                                        before_utc=cutoff, exclude_sha=source, observed_only=sizing76), None)
                except ValueError as exc:
                    if not sizing76:
                        raise
                    # The exact database ID is verified. A broken range projection
                    # cannot authorize a range shift or discredit another seat.
                    result[player] = dict(status="PROFILE_PARSE_ERROR", canonical_name=identity[0],
                                          reason=str(exc), cutoff_utc=cutoff)
                    continue
                if sizing76:
                    # The audit count must respect the same cutoff and source exclusion as the model.
                    count = group["reviewed_hands"] if group else 0
                else:
                    count = db.execute("""SELECT count(*) FROM profile_roster WHERE player_id=? AND (sb,bb,mode)=(?,?,?)""",
                                       (player, *game)).fetchone()[0]
                base = dict(canonical_name=identity[0], reviewed_records=count, cutoff_utc=cutoff)
                if group is None:
                    result[player] = dict(base, status="NO_PRIOR_PROVABLE_RECORDS" if count or sizing76 else "NO_MATCHING_GAME")
                    continue
                prepared = reviewed_profile(identity[0], group)
                series = {}
                dates = {}
                as_of = db.execute("SELECT julianday(?) * 24", (cutoff,)).fetchone()[0]
                for name, summary in group["metrics"].items():
                    slices = {}
                    for sample in summary["samples"]:
                        hand = sample["hand_id"]
                        if hand not in dates:
                            dates[hand] = db.execute("""SELECT COALESCE(
                                julianday(json_extract(h.raw_json,'$.ended_utc')),
                                (SELECT MIN(julianday(a.created_utc)) FROM audits a WHERE a.hand_id=h.id
                                 AND a.code IN ('reviewed_legacy_source','reviewed_capture_hand','verified_replay_auto_import'))
                            ) * 24 FROM hands h WHERE h.id=?""", (hand,)).fetchone()[0]
                        timestamp = dates[hand]
                        if timestamp is not None and timestamp < as_of:
                            for position in {None, sample["position"]}:
                                slices.setdefault(position, []).append((timestamp, int(sample["hit"])))
                    series[name] = [[position, sorted(rows)] for position, rows in slices.items()]
                result[player] = dict(base, status="PASSED_TO_ENGINE", eligible_records=group["reviewed_hands"],
                                      opportunities=prepared.metrics, modeled_reveals=prepared.reveals,
                                      opportunity_series=series, historical_as_of=as_of,
                                      shows=[{"hand_id": row["hand_id"], "cards": row["cards"],
                                              "kind": row["kind"], "source_id": row["source_id"],
                                              "frames": row["frames"]}
                                             for row in group["revealed"] if row["cards"]])
                if sizing76:
                    result[player]["sizing76"] = read_sizes(
                        player, group["revealed"], observed_hands=set(group["observed_hands"]))
    except (sqlite3.Error, OSError, ValueError) as exc:
        for player in player_ids:
            result[player] = {"status": "LOOKUP_ERROR", "reason": str(exc)}
    return result


def as_route(payload, street, frame):
    valid = []
    previous = 0
    for raw in payload:
        event = RouteAction(**raw)
        evidence_frames = (raw.get("evidence") or "").split(":", 2)[:2]
        if event.kind == "unknown":
            break
        if (event.street not in BOARD_COUNT or BOARD_COUNT[event.street] > BOARD_COUNT[street]
                or type(event.sequence) is not int or event.sequence <= previous
                or len(evidence_frames) != 2
                or any(not value.isdigit() or int(value) > frame for value in evidence_frames)):
            break
        previous = event.sequence
        valid.append(event)
    return tuple(valid)


def calibrated_tendency(item, name, position, neutral, check):
    candidates = [(p, rows) for p, rows in item.get("opportunity_series", {}).get(name, ())
                  if (p is None or p == position) and len(rows) >= 12]
    for _, rows in sorted(candidates, key=lambda row: row[0] is not None, reverse=True):
        prior = (8*neutral, 8*(1-neutral))
        as_of = item["historical_as_of"]
        half_life = 30*24
        cutoff = rows[-max(5, len(rows)//4)][0]
        calibration = holdout(rows, cutoff, half_life=half_life, prior=prior, stationary=True, check=check)
        if calibration["status"] != "VALIDATED":
            continue
        neutral_brier = calibration["observed"]*(1-neutral)**2 + (1-calibration["observed"])*neutral**2
        if calibration["brier"] > neutral_brier:
            continue
        model = stationary_model(rows, as_of, half_life=half_life, prior=prior, check=check)
        if model["effective_sample_count"] >= 5:
            return dict(model, calibration=calibration, neutral_rate=neutral, half_life_hours=half_life)
    return None


def _prefix_weights(weights, support, models, metrics, factors, conditional, applicable, steps, check):
    """Replay just this player's observed actions, retaining all then-possible hands.

    The sampling support excludes the current board. The audit starts before
    the board and removes cards only when revealed, so exposing the river
    cannot rewrite an earlier frequency. Both use the same likelihood product.
    """
    mass = dict(support if support is not None else weights)
    for name in metrics:
        shift = (models[name]["mean"]-models[name]["neutral_rate"])/3
        for hand in mass:
            mass[hand] *= 1 + (1-strength(hand,()))*shift
    visible = ()
    for (i, action, board), step in zip(applicable,steps,strict=True):
        if board != visible:
            mass = {hand:w for hand,w in mass.items() if hand[0] not in board and hand[1] not in board}
            visible = board
        before = [0.,0.,0.]
        after = [0.,0.,0.]
        adjustments = tuple(map(float,factors.get(i,(1,1,1))))
        probability = conditional[i]
        for j,(hand,value) in enumerate(mass.items()):
            if j%64 == 0:
                check()
            tier = strength(hand,board)
            before[tier] += value
            mass[hand] = updated = value*float(probability(hand))*adjustments[tier]
            after[tier] += updated
        old, new = sum(before), sum(after)
        if not old>0 or not new>0:
            raise ValueError("No legal support for the observed route")
        step["range_change"] = dict(combos=len(mass),before_mass=[v/old for v in before],
                                    after_mass=[v/new for v in after])
        # A common normalizer never changes the conditional distribution.
        for hand in mass:
            mass[hand] /= new
    # A street can advance before this seat acts again. Apply the remaining
    # visible blockers once here, in the exact order expected by the sampler.
    total = sum(mass[h] for h in weights)
    return {h:max(1,round(mass[h]*10_000_000/total)) for h in weights}


def adjusted_weights(weights, board, seat, positions, prefix, item, switches, bb, check, *,
                     preflop=None, postflop=None, prefix_support=None):
    """Apply bounded weights without widening the reviewed physical support."""
    use_profile, use_route = switches
    profile = None
    if use_profile and item.get("status") == "PASSED_TO_ENGINE":
        reveals = tuple((h, s, k, p, tuple(shape), band, tuple(map(tuple, earlier)), tier)
                        for h, s, k, p, shape, band, earlier, tier in item["modeled_reveals"]
                        if not (preflop is not None and s == "preflop" and k == "raise"))
        profile = LiveProfile("", tuple(map(tuple, item["opportunities"])), reveals, bb)
    steps = []
    metrics, models = {}, {}
    if profile:
        pos = positions.get(seat)
        # Use one preflop prior. VPIP and PFR are overlapping outcomes.
        if postflop is not None:
            # A later limp-reraise must not replace the prior used for the limp.
            first = next((a for a in prefix if a.seat==seat and a.street=="preflop"),None)
            raised = first is not None and first.kind=="raise"
        else:
            raised = any(a.seat == seat and a.street == "preflop" and a.kind == "raise" for a in prefix)
        name = "pfr" if raised else "vpip"
        model = calibrated_tendency(item, name, pos, 1/3, check)
        if model:
            metrics[name] = (model["successes"], model["opportunities"])
            models[name] = model
    reveal_trace = {}
    factors, used = (live_adjustments(prefix, board, {seat: profile}, positions, reveal_trace=reveal_trace, skip_tendencies=True)
                     if profile and use_route else ({}, {}))
    if profile and use_route:
        for i, action in enumerate(prefix):
            if action.seat != seat or any(e.kind == "unknown" for e in prefix[:i]):
                continue
            for name in action_context(action, prefix[:i], seat, positions.get(seat)):
                model = calibrated_tendency(item, name, positions.get(seat), .5, check)
                if model is None:
                    continue
                shift = Fraction(str(.5-model["mean"]))
                if action.kind == "check" or "fold_to" in name:
                    shift = -shift
                old = factors.get(i, (1, 1, 1))
                factors[i] = (old[0]*(1-shift), old[1], old[2]*(1+shift))
                used[seat, name] = (model["successes"], model["opportunities"])
                models[f"{name}:{action.sequence}"] = model
                break
    conditional = {}
    for index, action in enumerate(prefix):
        if not use_route or action.seat != seat or action.kind not in LIKELIHOODS:
            continue
        step = dict(sequence=action.sequence, street=action.street, amount=action.amount,
                    pot_before=action.pot_before, action=action.kind, evidence=action.evidence)
        if preflop is not None and action.street == "preflop":
            from .ranges75 import action_likelihood
            from .prebase73 import MODEL
            context = preflop[index].copy()
            sizing = context.pop("sizing76", None)
            conditional[index] = action_likelihood(action.kind, context)
            step["preflop"] = dict(context, model=MODEL, uses_price=bool(context["due"]),
                                    own_raise_size_modeled=False, history_response_mix=False)
            if sizing is not None:
                from .sizing76 import fit_size
                ratios, report = fit_size(sizing, item.get("sizing76") if profile else None)
                step["preflop"].update(sizing76=report, own_raise_size_modeled=ratios is not None)
                if ratios is not None:
                    old = factors.get(index, (1, 1, 1))
                    factors[index] = tuple(v*Fraction(r) for v, r in zip(old, ratios, strict=True))
        elif postflop is not None and action.street != "preflop":
            from .ranges78 import action_likelihood as post_likelihood
            context = postflop[index]
            public = tuple(board[:BOARD_COUNT[action.street]])
            if len(public) != BOARD_COUNT[action.street]:
                raise ValueError("Incomplete public cards for the observed response")
            conditional[index] = post_likelihood(action.kind,context,public)
            step["postflop"] = dict(context,model="postprior70",board_count=len(public),
                                     uses_price=bool(context["due"]),own_raise_size_modeled=False,
                                     history_response_mix=False)
        steps.append(step)
    applicable = [(i, a, tuple(board[:BOARD_COUNT[a.street]])) for i, a in enumerate(prefix)
                  if use_route and a.seat == seat and a.kind in LIKELIHOODS]
    evidence = {key: value for (actor, key), value in used.items() if actor == seat}
    audit = dict(profile_status=item.get("status", "IDENTITY_UNCONFIRMED"),
                 calibrated_models=models,
                 adopted_reveal_hand_ids=reveal_trace,
                 opportunities={**metrics, **{k:v for k,v in evidence.items() if not k.startswith("reveal@")}},
                 show_samples={k:v[1] for k,v in evidence.items() if k.startswith("reveal@")},
                 route=steps)
    if postflop is not None and profile:
        audit["entry_prior"] = dict(metric="pfr" if raised else "vpip",
                                    sequence=first.sequence if first else None, applied=bool(metrics))
    if not applicable and not metrics:
        return weights, audit
    if postflop is not None and preflop is not None:
        return _prefix_weights(weights,prefix_support,models,metrics,factors,
                               conditional,applicable,steps,check), audit
    posterior = {}
    for index, (cards, weight) in enumerate(weights.items()):
        if index % 64 == 0:
            check()
        prior_tier = strength(cards, ())
        # Small shifts around the neutral prior. A wider historical entry range adds mass to weaker holdings.
        scale = Fraction(1)
        for name, model in models.items():
            if name not in metrics:
                continue
            shift = Fraction(str((model["mean"]-model["neutral_rate"])/3))
            scale *= 1 + (1-prior_tier)*shift
        for i, action, at_street in applicable:
            tier = strength(cards, at_street)
            probability = conditional[i](cards) if i in conditional else likelihood(action, tier, None)
            scale *= probability*factors.get(i, (1, 1, 1))[tier]
        posterior[cards] = scale*weight
    denominator = sum(posterior.values())
    distribution = {cards: mass/denominator for cards, mass in posterior.items()}
    # Keep every legal combination positive, and match the engine's integral range representation.
    adjusted = {cards: max(1, round(weight*10_000_000)) for cards, weight in distribution.items()}
    return adjusted, audit
