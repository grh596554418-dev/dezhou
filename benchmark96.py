"""Freeze v95 decisions and compare later replay82 reports by the same input groups.

freeze and compare are pure report operations. run and probe call the real offline
training worker, formatter, temporary log and independent HiGHS check. They hold
the display clock fixed and do not measure live latency, win rate or profit.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


REPORTS = Path(__file__).resolve().parent / "poker_ai_pro_reports"
SOURCE = REPORTS / "windows95.json"
BASELINE = REPORTS / "baseline96.json"
SOURCE_SHA = "8d87af3e89dfb069081ca67d6382670a113fc356902a76b3cff60abaf5b3c8fb"
HIGH, MIXED, STABLE, BLOCKED = "高度不确定", "存在分歧", "较稳定", "blocked"
IDENTITY = ("session", "frames", "first_frame", "last_frame", "first_input", "input", "street",
            "first_timestamp", "last_timestamp", "first_capture_ns", "last_capture_ns", "seed")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _unique(items):
    row = dict(items)
    need(len(row) == len(items), "Duplicate JSON member")
    return row


def load(path):
    data = json.loads(Path(path).read_bytes(), object_pairs_hook=_unique)
    json.dumps(data, allow_nan=False)
    return data


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _action(item):
    return (isinstance(item, list) and len(item) == 2
            and item[0] in ("FOLD", "CHECK", "CALL", "BET", "RAISE", "ALL_IN")
            and type(item[1]) is int and item[1] >= 0)


def key(row):
    return f'{row["session"]}{row["first_frame"]}'


def _check_row(row):
    name = key(row)
    frames = row["frames"]
    need(row["session"] in ("a", "b") and frames and all(type(x) is int and x >= 0 for x in frames)
         and frames == sorted(set(frames)) and (frames[0], frames[-1]) == (row["first_frame"], row["last_frame"])
         and all(_sha(row[k]) for k in ("input", "first_input", "payoff_sha")), name+" frame identity")
    need(row["log_verified"] is True and row["exact_bundle"] == "not_loaded" and type(row["n"]) is int
         and row["n"] > 0 and _number(row["worker_ms"]) and row["worker_ms"] >= 0, name+" worker/log")
    audit = row["verify81"]
    shown = row["displayed"]
    conf = row["confidence"]
    if row["level"] == BLOCKED:
        need(row["status"] == "missing_total" and row["source"] == "none" and row["first"] is None
             and shown == [] and audit["status"] == "skipped" and audit["reason"] == BLOCKED
             and conf is None and row["lp_error"] is None and row["theory81"]["kind"] == BLOCKED
             and row["payoff_sha"] == fingerprint(None), name+" blocked result contains decisions")
        return
    need(row["level"] == "B" and row["status"] == "ready" and row["source"] == "estimate"
         and row["method"] == audit["method"] == "restricted_maximin"
         and audit["status"] == "verified" and audit["reason"] == "ok" and audit["formal"] is False
         and _number(row["lp_error"]) and 0 <= row["lp_error"] < 1e-7 and _number(audit["gap"])
         and abs(audit["gap"]) <= 1e-6 and row["payoff_sha"] != fingerprint(None), name+" verification")
    size = audit["rows"]
    need(type(size) is int and size > 0 and isinstance(shown, list) and len(shown) == min(size, 3)
         and all(_action(a) for a in shown) and len(set(map(tuple, shown))) == len(shown)
         and row["first"] == shown[0], name+" displayed actions")
    ev = audit["ev95"]
    need(ev["status"] == "verified" and ev["game"] == "classic-squid"
         and all(type(ev[k]) is int and 0 <= ev[k] < size for k in ("leader_policy", "leader_total", "leader_chip"))
         and ev["leader_policy"] == conf["lead"] and ev["leader_total"] in ev["total_leads"]
         and ev["leader_chip"] in ev["chip_leads"]
         and ev["changed"] is set(ev["chip_leads"]).isdisjoint(ev["total_leads"])
         and ev["policy_changed"] is (ev["leader_policy"] not in ev["total_leads"])
         and all(_number(ev[k]) and ev[k] >= 0 for k in ("chip_gap", "total_gap")), name+" EV leaders")
    switches = conf["switches"]
    need(conf["label"] in (HIGH, MIXED, STABLE) and isinstance(conf["reasons"], list)
         and all(isinstance(v, str) and v for v in conf["reasons"])
         and isinstance(switches, dict) and all(v in ("action", "size") for v in switches.values())
         and type(conf["all_in_contender"]) is bool and type(row["overlap"]) is bool
         and row["scenario_sensitive"] is ("scenario" in switches)
         and conf["risk_changed"] is ("pressure" in switches)
         and _number(conf["effective_samples"]) and 0 < conf["effective_samples"] <= row["n"]+1e-6,
         name+" confidence")


def _item(row):
    _check_row(row)
    conf = row["confidence"]
    ev = row["verify81"].get("ev95", {})
    item = {k: row[k] for k in (*IDENTITY, "n", "level", "first", "displayed", "status", "payoff_sha",
                               "overlap", "scenario_sensitive", "worker_ms", "lp_error")}
    if not conf:
        detail = row["theory81"]["detail"].splitlines()
        return dict(item, key=key(row), label=BLOCKED, reasons=[detail[-1]], switches={}, signals=[])
    signals = [f"{k}.{v}" for k, v in sorted(conf["switches"].items())]
    if row["overlap"]:
        signals.append("sampling_overlap")
        if conf["all_in_contender"]:
            signals.append("all_in_overlap")
    return dict(item, key=key(row), label=conf["label"], reasons=conf["reasons"], switches=conf["switches"],
                signals=signals, effective_samples=conf["effective_samples"], all_in=conf["all_in_contender"],
                chip_total_disagree=ev["changed"], policy_total_disagree=ev["policy_changed"],
                chip_gap=ev["chip_gap"], total_gap=ev["total_gap"])


def _items(report):
    need(type(report["version"]) is int and report["version"] >= 95 and _sha(report["history_sha"]),
         "Not a versioned replay report")
    rows = [_item(r) for r in report["runs"]]
    frames = {(r["session"], f) for r in rows for f in r["frames"]}
    need(len(rows) == len({r["key"] for r in rows}) == len({r["input"] for r in rows}) == 110
         and len(frames) == sum(len(r["frames"]) for r in rows) == report["valid_frames"] == 407,
         "Incomplete or duplicate groups/frames")
    gaps = [r["lp_error"] for r in rows if r["lp_error"] is not None]
    need(report["levels"] == Counter(r["level"] for r in rows) and report["log_verified"] == len(rows)
         and report["verification"] == Counter(r["verify81"]["status"] for r in report["runs"])
         and report["lp_checked"] == len(gaps) and report["max_lp_error"] == max(gaps, default=None),
         "Aggregate verification inconsistent with groups")
    return rows


def summarize(rows):
    return dict(groups=len(rows), frames=sum(len(r["frames"]) for r in rows),
                levels=Counter(r["level"] for r in rows), categories=Counter(r["label"] for r in rows),
                streets=Counter(r["street"] for r in rows), actions=Counter(r["first"][0] for r in rows if r["first"]),
                reasons=Counter(reason for r in rows for reason in r["reasons"]),
                signals=Counter(signal for r in rows for signal in r["signals"]),
                chip_total_disagree=sum(bool(r.get("chip_total_disagree")) for r in rows),
                policy_total_disagree=sum(bool(r.get("policy_total_disagree")) for r in rows))


def freeze():
    raw = SOURCE.read_bytes()
    need(sha256(raw).hexdigest() == SOURCE_SHA, "Frozen windows95 source changed")
    source = json.loads(raw, object_pairs_hook=_unique)
    rows = _items(source)
    focus = [r for r in rows if r["label"] == HIGH]
    need(summarize(rows)["categories"] == {HIGH: 41, MIXED: 24, STABLE: 16, BLOCKED: 29},
         "Unexpected frozen populations")
    return dict(schema=96, source_version=95, source_sha256=SOURCE_SHA, history_sha=source["history_sha"],
                rejected=source["rejected"], method=source["method"], groups_sha256=fingerprint(rows),
                summary=summarize(rows), focus_keys=[r["key"] for r in focus], focus_summary=summarize(focus),
                seed_variation=source["seed_variation"], runs=rows)


def baseline():
    frozen = load(BASELINE)
    need(fingerprint(frozen) == fingerprint(freeze()), "Baseline differs from frozen source")
    return frozen


def _delta(old, new):
    name = old["key"]
    need(all(old[k] == new[k] for k in IDENTITY), name+" changed decision input, frame history or seed")
    a, b = old["first"], new["first"]
    change = ("still_blocked" if not a and not b else "unblocked" if not a else "newly_blocked" if not b
              else "action" if a[0] != b[0] else "size" if a[1] != b[1] else "same")
    return dict(key=name, input=old["input"], focus=old["label"] == HIGH, transition=change,
                before=old["label"], after=new["label"], previous=a, current=b,
                rank_changed=old["displayed"] != new["displayed"], payoff_changed=old["payoff_sha"] != new["payoff_sha"],
                samples=[old["n"], new["n"]], worker_ms=[old["worker_ms"], new["worker_ms"]],
                effective_samples=[old.get("effective_samples"), new.get("effective_samples")],
                reasons_before=old["reasons"], reasons_after=new["reasons"],
                signals_removed=sorted(set(old["signals"])-set(new["signals"])),
                signals_added=sorted(set(new["signals"])-set(old["signals"])))


def _changes(rows):
    return dict(groups=len(rows), choices=Counter(r["transition"] for r in rows),
                transitions=Counter(r["before"]+" → "+r["after"] for r in rows),
                payoff_changes=sum(r["payoff_changed"] for r in rows),
                rank_changes=sum(r["rank_changed"] for r in rows),
                sample_count_changes=sum(r["samples"][0] != r["samples"][1] for r in rows),
                added=Counter(k for r in rows for k in r["signals_added"]),
                removed=Counter(k for r in rows for k in r["signals_removed"]))


def _compare(report):
    frozen = baseline()
    need(all(report[k] == frozen[k] for k in ("history_sha", "rejected", "method")), "Incompatible replay inputs")
    lookup = {r["key"]: r for r in _items(report)}
    need(set(lookup) == {r["key"] for r in frozen["runs"]}, "Different group membership")
    rows = [_delta(old, lookup[old["key"]]) for old in frozen["runs"]]
    high = [r for r in rows if r["focus"]]
    return dict(schema=96, source_version=95, version=report["version"], history_sha=report["history_sha"],
                source_sha256=SOURCE_SHA, candidate_sha256=fingerprint(report), summary=summarize(lookup.values()),
                changes=_changes(rows), frozen_high=_changes(high),
                frozen_high_summary=summarize([lookup[k] for k in frozen["focus_keys"]]),
                newly_high=[r["key"] for r in rows if r["after"] == HIGH and not r["focus"]],
                scope="One paired result per group, last decision frame. Focus stays fixed at the original 41. "
                      "Changes and confidence categories do not measure correctness or profitability.",
                runs=rows)


def compare(report):
    """Reject malformed or mismatched pairs before returning any comparison."""
    try:
        return _compare(report)
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError) as error:
        raise ValueError(f"Malformed replay evidence: {error}") from error


def probe(root, keys):
    """Validate a named subset only. Never emit a partial windows report."""
    import replay82
    if not __debug__:
        raise RuntimeError("Replay acceptance requires Python assertions")
    frozen = baseline()
    index = {r["key"]: r for r in frozen["runs"]}
    need(keys and len(set(keys)) == len(keys) and all(k in index for k in keys), "Unknown or duplicate probe")
    db = root/"poker_ai_pro_history.sqlite"
    need(replay82.history_sha(db) == frozen["history_sha"], "Wrong frozen history")
    jobs, rejected, _ = replay82.groups(root)
    need(rejected == frozen["rejected"], "Changed input rejection")
    replay82.timings(root, jobs)
    jobs = {key(job[0]): job for job in jobs}
    rows = [_delta(index[k], _item(replay82.one(jobs[k]))) for k in keys]
    need(replay82.history_sha(db) == frozen["history_sha"], "History changed during probe")
    return dict(scope="subset", version=replay82.LIVE_PANEL_VERSION, groups=len(rows), pairs=rows)


def save(path, data):
    need(path.suffix.lower() == ".json" and path.resolve() not in (SOURCE.resolve(), BASELINE.resolve()),
         "Choose an independent JSON output")
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="op", required=True)
    commands.add_parser("freeze")
    for cmd in ("compare", "run", "probe"):
        p = commands.add_parser(cmd)
        if cmd in ("run", "probe"):
            p.add_argument("project", type=Path)
        if cmd != "probe":
            p.add_argument("windows", type=Path)
        p.add_argument("out", type=Path)
        if cmd == "run":
            p.add_argument("--workers", type=int, choices=range(1, 6), default=4)
            p.add_argument("--skip-seeds", action="store_true")
        elif cmd == "probe":
            p.add_argument("--keys", nargs="+", required=True)
    args = parser.parse_args()
    if args.op == "freeze":
        record = freeze()
        BASELINE.write_text(json.dumps(record, indent=1, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        print(record["summary"])
        return
    if args.op == "probe":
        data = probe(args.project.resolve(), args.keys)
    else:
        need(args.windows.resolve() != args.out.resolve(), "Inputs and output must differ")
        if args.op == "run":
            import replay82
            baseline()
            report = replay82.run(args.project.resolve(), args.workers, not args.skip_seeds)
        else:
            report = load(args.windows)
        data = compare(report)
        if args.op == "run":
            save(args.windows, report)
    save(args.out, data)
    print(data.get("changes", data.get("groups")))


if __name__ == "__main__":
    main()
