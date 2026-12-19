"""Frozen dynamic167 decision benchmark. No UI or profile database access.

freeze([run_dir, ...], path) audits and binds every decision to its original
input. load(path, 'train') returns cases. replay(case) passes only an input
snapshot and sampling parameters to the engine. Labels describe the recorded
line, never the counterfactual outcome of a different action. Net chips are
per hand, exclude squid settlement and must not be summed across decisions.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from . import audit168, base73, batch115, dynamic167, engine121, hand112
from .round162 import Round
from .sampling76 import training_budget


GROUPS = ("train", "holdout")
STREETS = ("preflop", "flop", "turn", "river")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _response(events, i):
    action = events[i]
    if action["kind"] != "ALL_IN" or action["target"] <= action["high"]:
        return dict(jam=False, called=None, callers=None)
    # All seats start with 100 BB. After a shove, only calls or folds remain.
    callers = [a["seat"] for a in events[i+1:] if a["paid"] > 0]
    return dict(jam=True, called=bool(callers), callers=callers)


def _extract(row, cfg, origin):
    state = Round.from_dict(row["state"])
    slots = {int(k): v for k, v in row["seats"].items()}
    deal = dynamic167._deal(row["seed"], slots, row["button"], state.bb)
    events = row["actions"]
    cases = []

    def choose(view):
        i = len(view.history)
        action = events[i]
        if view.seat == 1:
            note = row["engine"][len(cases)]
            record = engine121.snapshot(view, dynamic=(state, slots))
            _check(note["index"] == i and note["input_sha256"] == base73.digest(record["input_snapshot"]),
                   "本方视角与原日志不符")
            label = dict(origin, hand_seed=row["seed"], index=i, street=view.street,
                         input_sha256=note["input_sha256"], move=note["move"],
                         options=note["options"], logged_samples=note["samples"],
                         bb=state.bb, hero_net_chips=row["net"]["1"], **_response(events, i))
            cases.append(dict(record=record, seed=note["seed"], samples=cfg["samples"], label=label))
        return action["kind"], action["target"]

    hand112._play(deal, choose, tuple(sorted(slots)), None)
    _check(len(cases) == len(row["engine"]), "遗漏本方决策")
    return cases


def _summary(cases):
    def empty():
        return dict(decisions=0, jams=0, called=0, controls=0)

    stats = {g: dict(empty(), streets={s: empty() for s in STREETS}) for g in GROUPS}
    hands = {g: set() for g in GROUPS}
    seen = set()
    for case in cases:
        label = case["label"]
        group, street = label["group"], label["street"]
        ident = label["hand_seed"], label["index"]
        _check(ident not in seen and ident[0] // 10000 == label["episode_seed"]
               and label["episode_seed"] % 2 == GROUPS.index(group), "样本重复或训练留出混用")
        seen.add(ident)
        hands[group].add(ident[0])
        for bucket in (stats[group], stats[group]["streets"][street]):
            bucket["decisions"] += 1
            bucket["jams" if label["jam"] else "controls"] += 1
            bucket["called"] += int(label["called"] is True)
    for group in GROUPS:
        stats[group]["hands"] = len(hands[group])
    return stats


def _manifest(root):
    paths = [root / "settings.json", root / "report.json"]
    for group in GROUPS:
        paths.extend(sorted((root / group).glob("*.json")))
    return {p.relative_to(root).as_posix(): batch115._digest(batch115.read(p)) for p in paths}


def _build(directories):
    sources, cases, episodes = [], [], set()
    for root in map(Path, directories):
        manifest = _manifest(root)
        counts = audit168.audit(root)
        cfg = batch115.read(root / "settings.json")
        _check(cfg["engine"], "需要正式引擎自我对弈日志")
        sources.append(dict(settings=cfg, files=manifest))
        for group in GROUPS:
            start = len(cases)
            for i in range(counts[group]["rounds"]):
                filename = f"{group}/{i:06}.json"
                unit = batch115.read(root / filename)
                _check(batch115._digest(unit) == manifest[filename], "读取时日志变动")
                _check(unit["seed"] not in episodes, "跨来源轮次种子重复")
                episodes.add(unit["seed"])
                origin = dict(group=group, source_seed=cfg["seed"], file=filename,
                              episode_seed=unit["seed"], mode=unit["mode"])
                for row in unit["hands"]:
                    cases.extend(_extract(row, cfg, origin))
            _check(len(cases) - start == counts[group]["engine_actions"], "源日志决策数不符")
        _check(manifest == _manifest(root), "核验时日志变动")
    _check(cases, "没有引擎决策可冻结")
    cases.sort(key=lambda c: (c["label"]["hand_seed"], c["label"]["index"]))
    sources.sort(key=lambda s: s["settings"]["seed"])
    return dict(schema=169, sources=sources, stats=_summary(cases), cases=cases)


def freeze(directories, path):
    """Create a deterministic, hash-bound archive. Existing paths are never replaced."""
    data = _build(directories)
    batch115.publish(path, data)
    written = _read(path)
    _check(batch115._digest(written) == batch115._digest(data), "基准写入后复验失败")
    return written["stats"]


def _input(case):
    raw = case["record"]["input_snapshot"]
    label = case["label"]
    _check(base73.digest(raw) == label["input_sha256"]
           and label["street"] == raw["state"]["street"]
           and label["index"] == len(raw["replay"]["actions"])
           and case["seed"] == label["hand_seed"] + label["index"], "输入快照或采样种子不符")
    return raw


def _read(path):
    data = batch115.read(path)
    _check(data["schema"] == 169 and data["cases"] and data["stats"] == _summary(data["cases"]),
           "基准版本或汇总不符")
    for case in data["cases"]:
        _input(case)
    return data


def verify(path, directories=None):
    """Optionally rebuild from audited sources, including the evaluation labels."""
    data = _read(path)
    if directories is not None:
        _check(batch115._digest(data) == batch115._digest(_build(directories)), "冻结基准与源日志不符")
    return data["stats"]


def load(path, group=None):
    _check(group is None or group in GROUPS, "未知数据分组")
    return [c for c in _read(path)["cases"] if group is None or c["label"]["group"] == group]


def replay(case, solver=None, samples=None):
    """Return the raw engine result. Never pass labels or the source log to solver."""
    record = dict(input_snapshot=deepcopy(_input(case)))
    budget = batch115.integer("采样", case["samples"] if samples is None else samples, 1, 30000)
    seed = batch115.integer("采样种子", case["seed"], 0)
    with training_budget():
        return (base73.run if solver is None else solver)(
            record, seed=seed, samples=budget, refine=False, sampling_risk=False)


def repeat(case):
    """Return whether the verified panel recommendation matches the recorded move."""
    from .offline_review.unified69 import estimate

    q = replay(case)
    raw = case["record"]["input_snapshot"]
    decision = estimate(q, lambda _: "", require_verified=True, snapshot=raw)
    _check(decision["status"] == "ready" and decision.get("actions"), "重放未通过引擎审核")
    lead = decision["actions"][0]
    return [lead["action"], 0 if lead["action"] == "FOLD" else lead["target"]] == case["label"]["move"]


def main(argv=None):
    cli = argparse.ArgumentParser(description="冻结、复验或重放全下决策与非推注对照")
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("freeze", "verify", "replay"):
        sub = commands.add_parser(name)
        sub.add_argument("path", type=Path)
        if name == "replay":
            sub.add_argument("--group", choices=GROUPS)
        else:
            sub.add_argument("directories", nargs="+" if name == "freeze" else "*", type=Path)
    args = cli.parse_args(argv)
    try:
        if args.command == "freeze":
            stats = freeze(args.directories, args.path)
        elif args.command == "verify":
            stats = verify(args.path, args.directories or None)
        else:
            cases = load(args.path, args.group)
            matched = sum(repeat(c) for c in cases)
            print(f"原动作一致 {matched}/{len(cases)}，仅核验模拟决策，不代表实战收益。")
            return int(matched != len(cases))
        print(json.dumps(stats, ensure_ascii=False, sort_keys=True))
        return 0
    except (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
