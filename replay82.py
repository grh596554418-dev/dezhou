"""Recheck corrected replay groups, training decisions and restricted games.

Offline only. The training controller's decision stays current during each
job. Worker time here is not a measurement of physical screen latency.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from accept75 import ROOT, HandProfileSnapshot, check, history_sha
from quality75 import independent_value, run_pinned
from windows75 import (verify, iter_corrected, digest, bind_input, TableState,
                       as_route, positions_by_seat, paths, read)
from poker_ai_pro.g54_preflop_approx import validate_route
from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, display
from poker_ai_pro.offline_review.unified69 import estimate, ranked
from poker_ai_pro.ranges78 import postflop_contexts
from poker_ai_pro.verify81 import verify as verify_strategy


KEYS = "hand_id street hero_cards visible_cards pot contributions stacks dealer squid_remaining squid_owners".split()
PROBES = {("a", 312), ("b", 855), ("b", 991), ("b", 2354), ("b", 3058), ("b", 4514)}


def groups(root):
    """Use v75's exact grouping key and independently check its stored frame lists."""
    result, rejected, probes = defaultdict(list), [], {}
    for session, frame, record in iter_corrected(root):
        x = record["input_snapshot"]
        s, p = x["state"], x["replay"]
        assert frame == p["frame"]
        try:
            verify(x)
        except ValueError as error:
            assert (session, frame) == ("b", 4931) and "pending actor" in str(error)
            rejected.append([session, frame, str(error)])
            continue
        validate_route(p)
        native = TableState(**{k: tuple(v) if isinstance(v, list) else v for k, v in s.items()})
        bound = bind_input(native, p)
        order = p["legal_rule_profile"]["clockwise_dealt_seats"]
        positions = positions_by_seat(s["dealer"], order, ring=order, heads_up_button="SB")
        postflop_contexts(bound, as_route(p["panel_route"], s["street"], frame), positions)
        route = [(a["street"], a["seat"], a["kind"], a.get("amount")) for a in p["panel_route"]]
        key = digest([session, *[s[k] for k in KEYS], p["reviewed_player_ids"], route])
        result[session, key].append((frame, record))
        if (session, frame) in PROBES:
            probes[session, frame] = record
    assert len(result) == 110 and sum(map(len, result.values())) == 407
    assert len(rejected) == 1 and set(probes) == PROBES
    previous = json.loads((ROOT / "windows75.json").read_bytes())
    assert previous["rejected"] == rejected
    jobs = []
    for ((session, _), entries), ref in zip(result.items(), previous["runs"], strict=True):
        frames = [i for i, _ in entries]
        first, last = entries[0][1]["input_snapshot"], entries[-1][1]["input_snapshot"]
        assert frames == sorted(set(frames)) == ref["frames"] and session == ref["session"]
        assert digest(last) == ref["input"]
        jobs.append((dict(session=session, frames=frames, first_frame=frames[0], last_frame=frames[-1],
                          first_timestamp=first["replay"]["timestamp"], last_timestamp=last["replay"]["timestamp"],
                          first_input=digest(first), input=ref["input"], level75=ref["level"],
                          first75=ref["first"]), entries[-1][1], root/"poker_ai_pro_history.sqlite"))
    return jobs, rejected, probes


def verify_matrix(q):
    check(q)
    b = q["baseline"]
    if b["level"] == "blocked" or b.get("method") == "conditional_enumeration":
        return None
    # quality75 solves the primal LP independently using scipy.optimize.linprog(method='highs').
    return float(independent_value(b))


def actions(rows):
    return [[a["action"], a["target"]] for a in rows]


def one(job):
    meta, record, db = job
    before = digest(record)
    rep = record["input_snapshot"]["replay"]
    snap = HandProfileSnapshot().pin(db, rep["hand_id"], rep["timestamp"])
    # Exercise the actual asynchronous calculate, display formatter and log path.
    # Suppress wall-clock expiry under parallel load while holding this input fixed.
    with closing(snap.db), closing(TrainingAdvice(clock=lambda: 0.)) as advice, TemporaryDirectory() as tmp:
        def refresh():
            return advice.update(record, history_db=db, profile_snapshot=snap)
        text = refresh()
        if advice.pending:
            advice.job.result(timeout=90)
            text = refresh()
        assert advice.rendered is not None, (meta, advice.decision)
        q, _ = advice.rendered
        b = q["baseline"]
        assert digest(record) == before and b["input_sha256"] == meta["input"]
        assert q["profile_snapshot"]["cutoff"] == rep["timestamp"]
        verification = verify_strategy(q, require_baseline=True)
        assert verification["status"] == ("skipped" if b["level"] == "blocked" else "verified"), (meta, verification)
        decision = estimate(q, display, require_verified=True)
        if b["level"] != "blocked":
            assert decision["verify81"] == verification
        if "verify81" in b:
            assert b["verify81"] == verification
        assert decision["text"] == text
        assert all(advice.decision[k] == v for k, v in decision.items())
        log = Path(tmp)/"one.jsonl"
        for _ in range(2):
            advice.log_rendered(log, rep["frame"], text)
        entry, = map(json.loads, log.read_bytes().splitlines())
        assert entry["frame"] == entry["decision_frame"] == meta["last_frame"]
        assert entry["decision"] == advice.decision and entry["text"] == text
        assert entry["baseline"] == b and entry["samples"] == q["samples"]
        metric, top = ranked(q)
        if b["level"] == "blocked":
            # Final v81 cleared even chip-only estimates from the suggestion log.
            # A blocked decision must not persist any candidates in either field.
            assert entry["metric"] is None and entry["actions"] == []
        else:
            assert entry["metric"] == metric and actions(entry["actions"]) == actions(top)
        shown = actions(decision["actions"])
        if b["level"] == "blocked":
            assert decision["status"] == "missing_total" and not shown and metric == "chip_ev"
        else:
            assert decision["source"] == "estimate" and 1 <= len(shown) <= 3
            assert shown == actions(top) and metric == "total_ev"
            for row, logged in zip(decision["actions"], entry["actions"], strict=True):
                assert all(logged[k] == v for k, v in row.items())
        ms = round(q["worker_timing_ms"]["compute"], 2)
    error = verify_matrix(q)
    return dict(meta, street=q["street"], n=q["samples"], level=b["level"], method=b.get("method"),
                seed=b.get("seed"), first=shown[0] if shown else None, displayed=shown,
                verify81=verification, theory81=decision.get("theory81"),
                status=decision["status"], source=decision["source"], exact_bundle=entry["decision"]["exact_bundle"],
                confidence=decision.get("confidence"), overlap=decision.get("sampling_overlap"),
                scenario_sensitive=decision.get("scenario_sensitive"), lp_error=error,
                payoff_sha=digest(b.get("payoff")), worker_ms=ms, log_verified=True,
                level_match=b["level"] == meta["level75"], first_match=meta["first75"] == (shown[0] if shown else None))


def seed_job(args):
    session, frame, record, db, seed = args
    q = run_pinned(record, db, seed=seed)
    b = q["baseline"]
    assert b["input_sha256"] == digest(record["input_snapshot"]) and b["level"] == "B"
    d = estimate(q, display, require_verified=True)
    assert d["verify81"]["status"] == "verified"
    return dict(session=session, frame=frame, seed=seed, n=q["samples"], input=b["input_sha256"],
                first=actions(d["actions"])[0], confidence=d.get("confidence"), verify81=d["verify81"],
                payoff_sha=digest(b["payoff"]), lp_error=verify_matrix(q))


def timings(root, jobs):
    decoded = []
    for label, points in (("a", (312, 1194)), ("b", (1429, 3058))):
        video, meta, _ = paths(root, label)
        for item, record, _ in jobs:
            if item["session"] != label:
                continue
            start, end = (meta[item[k]]["capture_ns"] for k in ("first_frame", "last_frame"))
            assert start <= end
            item.update(first_capture_ns=start, last_capture_ns=end, span_ms=(end-start)/1e6)
            for i in points:
                if i not in item["frames"]:
                    continue
                obs = read((str(video), i, [meta[i]["capture_ns"]]))[0]
                expected = record["input_snapshot"]["state"]["squid_remaining"]
                field = obs.fields.get("squid.remaining")
                decoded.append(dict(session=label, frame=i, status=obs.status, expected=expected,
                                    observed=field.value if field else None))
    assert len(decoded) == 4
    return decoded


def run(root, workers=4, seeds=True):
    if not __debug__:
        raise RuntimeError("Assertions required for replay acceptance")
    db = root/"poker_ai_pro_history.sqlite"
    sha = history_sha(db)
    jobs, rejected, probes = groups(root)
    decoded = timings(root, jobs)
    print("408 inputs checked, 110 groups, 1 rejection", flush=True)
    runs, extra = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, jobs):
            runs.append(row)
            if len(runs) % 10 == 0:
                print(len(runs), Counter(r["level"] for r in runs), flush=True)
        if seeds:
            tests = [(s, f, r, db, seed) for (s, f), r in probes.items() for seed in (21, 79, 313)]
            extra = list(pool.map(seed_job, tests))
    assert history_sha(db) == sha
    gaps = [r["lp_error"] for r in runs if r["lp_error"] is not None]
    changes = {}
    for label, frame in probes if seeds else ():
        choices = [r["first"] for r in extra if (r["session"], r["frame"]) == (label, frame)]
        assert len(choices) == 3
        changes[f"{label}{frame}"] = ("action" if len({a for a, _ in choices}) > 1 else
                                    "size" if len({t for _, t in choices}) > 1 else "same")
    return dict(version=LIVE_PANEL_VERSION, history_sha=sha, valid_frames=407, rejected=rejected,
                levels=Counter(r["level"] for r in runs), runs=runs, decoded=decoded,
                verification=Counter(r["verify81"]["status"] for r in runs),
                lp_checked=len(gaps), max_lp_error=max(gaps, default=None),
                log_verified=sum(r["log_verified"] for r in runs),
                method="TrainingAdvice estimate and log, fixed input clock, no visible widget",
                seed_runs=extra, seed_variation=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path, nargs="?", default=ROOT/"windows82.json")
    parser.add_argument("--workers", type=int, choices=(4, 5), default=4)
    parser.add_argument("--skip-seeds", action="store_true")
    args = parser.parse_args()
    report = run(args.root.resolve(), args.workers, not args.skip_seeds)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(report["levels"], report["lp_checked"], report["max_lp_error"], report["seed_variation"])
