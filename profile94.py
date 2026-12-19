"""Source-disjoint diagnosis and controlled response ablation on frozen history."""
from collections import Counter, defaultdict
from contextlib import closing
from math import fsum, isclose
from pathlib import Path
from unittest.mock import patch
import json
import sys

from accept67 import HandProfileSnapshot, CUTOFF, GAME, example
from accept75 import history_sha, inputs
from forecast67 import split, rm, ACTIONS
from poker_ai_pro.base73 import digest, run
from poker_ai_pro.history import calibration77 as model, postscan67, raise_responses as pre
from poker_ai_pro.offline_review.training_capture import display
from poker_ai_pro.offline_review.unified69 import estimate


def need(test, message):
    if not test:
        raise ValueError(message)


def rows_for(view, game, cutoff):
    rows = [dict(r, street="preflop") for r in pre.scan(None, game, cutoff, "", connection=view.db,
                                                       exclude_hero=True)]
    rows.extend(postscan67.scan(None, game, cutoff, "", connection=view.db))
    eligible = [r for r in rows if rm.training_allowed(r) and r["source_archive_sha256"] not in rm.HELD_OUT_SOURCES]
    need(all(r.get("game") == game and r["action"] in ACTIONS and r["player_id"] for r in eligible),
         "unexpected game, action or identity")
    need(len({(r["hand_id"], r["street"], r["seq"]) for r in eligible}) == len(eligible),
         "duplicate action")
    return eligible


def predict(index, row, *, anonymous=False, position=True):
    group, personal, audit = model.mixes(
        index, street=row["street"], kind=row["raise_number"], active=row["active"],
        position=row["position"] if position else None, prior=row["prior_call"], size=row["size"],
        depth=row["depth"], player=None if anonymous else row["player_id"])
    if personal[0]:
        test = audit["personal_validation"]
        need(not anonymous and test["status"] == "validated" and not test["shared_source"]
             and test["personal_brier"] < test["peer_brier"], "unvalidated personal signal")
    return group, personal, audit


def score(train, held):
    indices, result = {}, []
    for row in held:
        street = row["street"]
        if street not in indices:
            indices[street] = model.prepare(train, street, game=GAME)
        index = indices[street]
        # Same frequency proxy as forecast67. No private cards or target actions.
        c = Counter(x["action"] for x in train if x["street"] == street and
                    (x["active"] == 2) == (row["active"] == 2) and x["raise_number"] == row["raise_number"])
        prior = tuple((c[k]+1)/(sum(c.values())+3) for k in ACTIONS)
        anon, _, _ = predict(index, row, anonymous=True)
        group, personal, audit = predict(index, row)
        coarse, individual, _ = predict(index, row, position=False)
        mix = pre.shrunk_response
        predictions = dict(prior=prior, anonymous=mix(prior, anon), confirmed_peers=mix(prior, group),
                           confirmed=mix(mix(prior, group), personal),
                           without_position_or_deeper_match=mix(mix(prior, coarse), individual))
        errors = {}
        for name, vector in predictions.items():
            need(min(vector) >= 0 and isclose(sum(vector), 1), "bad response distribution")
            errors[name] = fsum((p-(a == row["action"]))**2 for p, a in zip(vector, ACTIONS))
        result.append(dict(hand=row["hand_id"], street=street, position=row["position"],
                           anonymous=bool(anon[0]), group=bool(group[0]), personal=bool(personal[0]),
                           level=audit["chosen_group"] or "none", reason=audit["personal_reason"], errors=errors))
    return result


def summary(records):
    if not records:
        return dict(status="no_test_opportunities")
    groups = defaultdict(list)
    for row in records:
        groups[row["hand"]].append(row)
    brier = {}
    for key in records[0]["errors"]:
        brier[key] = fsum(fsum(r["errors"][key] for r in rows)/len(rows) for rows in groups.values())/len(groups)
    return dict(hands=len(groups), opportunities=len(records), brier=brier,
                uses={key: sum(r[key] for r in records) for key in ("anonymous", "group", "personal")},
                matching=Counter(r["level"] for r in records), personal_reasons=Counter(r["reason"] for r in records))


def folds(view, rows, forward):
    batches = split(rows)
    results, all_scores = [], []
    for i, held in enumerate(batches):
        train = [r for j, other in enumerate(batches) if i != j for r in other]
        cutoff = CUTOFF
        if forward:
            # Scan again with the original SQL cutoff, including seat-correction times.
            earliest = min(r["as_of_julian"] for r in held)
            cutoff = view.db.execute("SELECT strftime('%Y-%m-%dT%H:%M:%fZ', ?)", (earliest,)).fetchone()[0]
            eligible = {r["hand_id"] for r in rows_for(view, GAME, cutoff)}
            train = [r for r in train if r["hand_id"] in eligible and r["as_of_julian"] < earliest]

        def hashes(group):
            return {r[k] for r in group for k in ("source_sha256", "source_archive_sha256")} - {None, ""}
        need(not hashes(train).intersection(hashes(held)) and
             not {r["hand_id"] for r in train}.intersection(r["hand_id"] for r in held), "source leak")
        records = score(train, held)
        all_scores.extend(records)
        results.append(dict(fold=i+1, train_hands=len({r["hand_id"] for r in train}),
                            cutoff=cutoff, test_sources=sorted(hashes(held)), held=summary(records)))
    return dict(source_groups=len(batches), overall=summary(all_scores), folds=results,
                strata={k: {v: summary([r for r in all_scores if r[k] == v])
                            for v in sorted({r[k] for r in all_scores})} for k in ("street", "position")})


def paired(record, db, view):
    key = digest(record)
    original = model.mixes
    plans = {}
    for variant in ("prior", "group", "full"):
        def controlled(*args, **kwargs):
            g, p, audit = original(*args, **kwargs)
            none = (0.,)*4
            return (g if variant != "prior" else none), (p if variant == "full" else none), audit
        with patch.object(model, "mixes", controlled):
            q = run(record, history_db=db, profile_snapshot=view, samples=1200, seed=21, refine=False)
        d = estimate(q, display, require_verified=True)
        need(d["status"] == "ready" and d["verify81"]["status"] == "verified" and digest(record) == key,
             "input drift or unverified output")
        lead = d["actions"][0]
        plans[variant] = dict(ranges=digest(q["ranges"]), candidates=q["baseline"]["actions"],
                              top=[lead["action"], lead["target"]], verified=d["verify81"]["status"],
                              rows=[[r["action"], r["target"], r["total_ev"], r["policy_weight"]]
                                    for r in q["actions"]])
    need(len({digest([p["ranges"], p["candidates"]]) for p in plans.values()}) == 1, "unpaired comparison")
    effects = q["baseline"]["calibration77"]
    reasons = Counter()
    for audit in q["history_responses"].values():
        reasons[audit["personal_reason"]] += audit["simulated_uses"]
    if not effects["personal_uses"]:
        need(plans["full"] == plans["group"], "unexplained individual change")
    return dict(input_digest=key, plans=plans, actual_full_model=effects, personal_reasons=reasons,
                response_effect=plans["prior"]["rows"] != plans["full"]["rows"],
                top_changed=plans["prior"]["top"] != plans["full"]["top"])


def evaluate(root):
    if not __debug__:
        raise RuntimeError("Frozen history checks require Python assertions")
    db = root/"poker_ai_pro_history.sqlite"
    before = history_sha(db)
    view = HandProfileSnapshot().pin(db, "profile94", CUTOFF)
    with closing(view.db):
        games = {tuple(game): rows_for(view, tuple(game), CUTOFF) for game in view.db.execute(
            "SELECT DISTINCT sb, bb, mode FROM profile_hands ORDER BY 1,2,3")}
        rows = games[GAME]
        other = {str(game): len(group) for game, group in games.items() if game != GAME}
        for game in games:
            if game == GAME:
                continue
            for street in {r["street"] for r in rows}:
                prepared = model.prepare(rows, street, game=game)
                for r in rows:
                    if r["street"] == street:
                        g, p, _ = predict(prepared, r)
                        need(not g[0] and not p[0], "wrong-game evidence accepted")
        diagnostic, temporal = folds(view, rows, False), folds(view, rows, True)
        records, _ = inputs(root)
        known = example(9, "preflop")
        known["input_snapshot"]["replay"]["reviewed_player_ids"] = {"5": 5}
        cases = {"synthetic_known": known, "synthetic_anonymous": example(9, "preflop"),
                 "replay_a312": records["a312_21"], "replay_b126": records["b126_21"]}
        comparisons = {k: paired(record, db, view) for k, record in cases.items()}
        need(not comparisons["synthetic_anonymous"]["actual_full_model"]["personal_uses"], "anonymous leakage")
        need(any(r["response_effect"] for r in comparisons.values()), "no response effects observed")
    need(before == history_sha(db), "history changed")
    return dict(version=94, history_sha256=before, cutoff=CUTOFF, game=GAME,
                scope="Connected-source holdout, one unit per hand per stratum. Lower multiclass Brier is better. "
                      "Frequency proxy ignores cards. Forward dates are data availability times, including bulk imports. "
                      "Paired controls disable only response layers, keeping ranges, candidates and seed 21 fixed "
                      "at 1200 samples without adaptive refinement. A policy difference is not a gain estimate.",
                other_game_opportunities=other, mismatched_game_uses=0,
                leave_source_out=diagnostic, earlier_only=temporal, paired=comparisons)


if __name__ == "__main__":
    result = evaluate(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    print(result["earlier_only"]["overall"])
    print({k: (x["response_effect"], x["top_changed"]) for k, x in result["paired"].items()})
