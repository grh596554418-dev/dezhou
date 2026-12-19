"""Replay classic-squid spots and explicitly labelled standard-game counterfactuals."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from accept75 import HandProfileSnapshot, history_sha, iter_corrected
from poker_ai_pro.base73 import digest
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.verify81 import verify


CASES = ("a312", "b2354", "b4514", "a13", "b4933")
INCOMPLETE = ("a13", "b4933")


def need(condition, info):
    if not condition:
        raise ValueError(info)


def ordinary(record):
    data = deepcopy(record)
    snap = data["input_snapshot"]
    state, replay = snap["state"], snap["replay"]
    replay["game"] = "standard"
    state.update(squid_remaining=None, squid_owners=None)
    replay["observed_squid"] = dict(remaining=None, ownership=None)
    for key in ("squid_rules_status", "squid_rules_issue", "squid_payment_rule"):
        replay.pop(key, None)
    data["input_snapshot_hash"] = digest(snap)
    return data


def action(row):
    return row["action"], row["target"]


def check_tamper(data, replay, folder, name, mutate):
    fake = deepcopy(data)
    mutate(fake)
    # Keep the original worker's stored success flag. It cannot authorize a changed result.
    audit = verify(fake, require_baseline=True)
    need(audit["status"] == "rejected", (name, audit))
    decision = estimate(fake, display, require_verified=True)
    need(decision["status"] == "verification_failed" and not decision["actions"], (name, decision))
    log = folder/(name+".jsonl")
    with closing(TrainingAdvice(clock=lambda: 0.)) as controller:
        controller.key = ("corrupt", name)
        controller.rendered = fake, replay
        controller.decision = decision
        controller.log_rendered(log, replay["frame"], decision["text"])
    entry, = map(json.loads, log.read_bytes().splitlines())
    need(not entry["actions"] and not entry["decision"]["actions"] and entry["metric"] is None, name)
    return audit["reason"]


def inspect(data, entry, snapshot, folder, blocked):
    base, rows = data["baseline"], data["actions"]
    replay = snapshot["replay"]
    game = replay["game"]
    audit = verify(data, require_baseline=True, snapshot=snapshot)
    need(base["verify81"] == audit, "verification drift")
    decision = estimate(data, display, require_verified=True)
    need(all(entry["decision"][k] == v for k, v in decision.items()), "recommendation/log mismatch")
    if blocked:
        need(base["level"] == "blocked" and decision["status"] == "missing_total"
             and not entry["actions"] and not decision["actions"] and entry["metric"] is None
             and all(r["total_ev"] is None for r in rows), "incomplete settlement leaked a ranking")
        reason = check_tamper(data, replay, folder, "forged_total",
                              lambda q: q["actions"][0].update(total_ev=0.))
        return dict(status=decision["status"], tamper={"forged_total": reason})
    need(audit["status"] == "verified" and decision["status"] == "ready", audit)
    settlement = base["settlement95"]
    report = audit["ev95"]
    need(settlement["game"] == report["game"] == game and entry["metric"] == "total_ev", report)
    detail = decision["ev95"]
    need(all(detail[k] == value for k, value in report.items()) and detail["detail"],
         "inconsistent displayed game or leader")
    need(len(detail["candidates"]) == len(rows) and all(
        all(row[k] == shown[k] for k in ("action", "target", "chip_ev", "squid_ev", "total_ev", "policy_weight"))
        for row, shown in zip(rows, detail["candidates"])), "displayed candidate components disagree")
    close = lambda a, b: isclose(a, b, rel_tol=0., abs_tol=1e-6)
    for row in rows:
        need(close(row["chip_ev"]+row["squid_ev"], row["total_ev"]), "inconsistent EV")
        if game == "standard":
            need(close(row["squid_ev"], 0.) and close(row["total_ev"], row["chip_ev"]), "unexpected transfer")
    candidates = sorted(range(len(rows)), reverse=True, key=lambda i: (
        rows[i]["policy_weight"], rows[i]["stress_min"], rows[i]["total_ev"], rows[i]["action"] == "CHECK"))
    top = candidates[0]
    need(top == report["leader_policy"], "policy leader")
    shown = [action(rows[i]) for i in candidates[:3]]
    need(shown == list(map(action, decision["actions"])) == list(map(action, entry["actions"])),
         "policy/action ranking")
    for i, logged in zip(candidates, entry["actions"]):
        need(all(rows[i][k] == logged[k] for k in ("chip_ev", "squid_ev", "total_ev", "policy_weight")),
             "EV or weight changed in log")
    leaders = {}
    for metric in ("chip", "total"):
        key = metric+"_ev"
        value = max(r[key] for r in rows)
        leaders[metric] = {i for i, r in enumerate(rows) if value-r[key] <= 1e-8}
        need(close(rows[report["leader_"+metric]][key], value) and
             close(value-rows[top][key], report[metric+"_gap"]), "leader gap "+metric)
    need(report["changed"] == leaders["chip"].isdisjoint(leaders["total"])
         and report["policy_changed"] == (top not in leaders["total"]), "inconsistent divergence flags")

    def offset(q):
        row = q["actions"][top]
        row.update(chip_ev=row["chip_ev"]+1., squid_ev=row["squid_ev"]-1.)

    wrong = "standard" if game == "classic-squid" else "classic-squid"
    controls = {
        "deleted_evidence": lambda q: q["baseline"].pop("settlement95"),
        "wrong_game": lambda q: q["baseline"]["settlement95"].update(game=wrong),
        "component_shift": offset,
        "missing_total": lambda q: q["actions"][top].update(total_ev=None),
        "changed_total": lambda q: q["actions"][top].update(total_ev=rows[top]["total_ev"]+1.),
    }
    if game == "classic-squid":
        controls.update(
            wrong_payment=lambda q: q["baseline"]["squid79"].update(payment_per_winner=0),
            erased_outcomes=lambda q: q["baseline"]["settlement95"].pop("counts"))
    rejected = {key: check_tamper(data, replay, folder, key, fn) for key, fn in controls.items()}
    # A plausible matrix for a different game must also fail against the
    # actual decision, even after its claimed input hash is rewritten.
    swapped = deepcopy(snapshot)
    swapped["replay"]["game"] = wrong
    copied = dict(data, baseline=dict(base, input_sha256=digest(swapped)))
    mismatch = verify(copied, require_baseline=True, snapshot=swapped)
    need(mismatch["status"] == "rejected" and mismatch["reason"] == "settlement95", mismatch)
    rejected["mismatched_input"] = mismatch["reason"]
    return dict(status="ready", shown=shown, report=report, tamper=rejected,
                rows=[{k: r[k] for k in ("action", "target", "chip_ev", "squid_ev", "total_ev",
                                         "policy_weight", "stress_min")} for r in rows])


def trial(job):
    db, label, record, counterfactual = job
    before = digest(record)
    rep = record["input_snapshot"]["replay"]
    snap = HandProfileSnapshot().pin(db, rep["hand_id"], rep["timestamp"])
    with closing(snap.db), closing(TrainingAdvice(clock=lambda: 0.)) as controller, TemporaryDirectory() as tmp:
        def update():
            return controller.update(record, history_db=db, profile_snapshot=snap)
        text = update()
        if controller.pending:
            controller.job.result(timeout=90)
            text = update()
        need(controller.rendered and digest(record) == before, (label, controller.decision))
        data, _ = controller.rendered
        folder = Path(tmp)
        log = folder/"actual.jsonl"
        for _ in range(2):
            controller.log_rendered(log, rep["frame"], text)
        entry, = map(json.loads, log.read_bytes().splitlines())
        need(entry["text"] == text == controller.decision["text"] and
             entry["frame"] == entry["decision_frame"] == rep["frame"] and
             entry["source_sha256"] == rep["source_sha256"] and
             entry["baseline"] == json.loads(json.dumps(data["baseline"])), "log binding mismatch")
        result = inspect(data, entry, record["input_snapshot"], folder, label in INCOMPLETE and not counterfactual)
        return dict(result, label=label, game=rep["game"], street=data["street"],
                    basis="standard_counterfactual" if counterfactual else "recorded_classic_squid",
                    samples=data["samples"], input_sha256=digest(record["input_snapshot"]),
                    verification=data["baseline"]["verify81"]["status"], log_entries=1)


def evaluate(project, workers):
    if not __debug__:
        raise RuntimeError("History check requires Python assertions")
    db = project/"poker_ai_pro_history.sqlite"
    before = history_sha(db)
    records, games = {}, Counter()
    for session, i, record in iter_corrected(project):
        games[record["input_snapshot"]["replay"]["game"]] += 1
        key = f"{session}{i}"
        if key in CASES:
            records[key] = record
    need(set(records) == set(CASES) and set(games) == {"classic-squid"}, "recorded games changed")
    jobs = [(db, k, ordinary(records[k]) if control else records[k], control)
            for k in CASES for control in (False, True)]
    if workers == 1:
        rows = list(map(trial, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(trial, jobs))
    need(history_sha(db) == before, "history changed")
    comparisons = {k: dict(classic=classic["shown"][0], standard=standard["shown"][0],
                           changed=classic["shown"][0] != standard["shown"][0])
                   for k, classic, standard in zip(CASES, rows[::2], rows[1::2]) if classic["status"] == "ready"}
    return dict(version=95, history_sha256=before, recorded_games=games,
                scope="Selected diagnostic cases. Standard results are counterfactuals with the same cards, bets, "
                      "positions and stacks. Game-specific history and rule assumptions may differ. "
                      "TrainingAdvice worker, formatter and actual temporary JSONL logging. "
                      "Fixed display clock, no UI timing or profit measurement.",
                cases=rows, paired=comparisons, tamper_checks=sum(len(r["tamper"]) for r in rows))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    if args.report.suffix.lower() != ".json" or args.project.resolve() in args.report.resolve().parents:
        parser.error("Choose a separate JSON report outside the input project.")
    report = evaluate(args.project, args.workers)
    args.report.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(report["paired"], report["tamper_checks"])
