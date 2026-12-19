"""Read-only, redacted replay checks against the original per-frame ledgers.

Run from a candidate project with python -B chain88.py SOURCE_ROOT --project .
The optional --partial window includes unreadable frames which must not bind.
Only JSON metrics go to stdout. Raw decision logs live in a temporary directory.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True


class AuditError(Exception):
    """Only these fixed, non-sensitive failure codes may be exported."""


def require(ok, category):
    if not ok:
        raise AuditError(category)


def action_keys(replay):
    return [(a["street"], a["seat"], a["kind"], a["amount"], a["pot_before"])
            for a in replay["panel_route"]]


def check_window(inputs, label, first, last, tmp):
    from replay60 import read
    from poker_ai_pro.live_g54 import LiveG54, LivePrefix
    from poker_ai_pro.offline_review.readouts import HandPositions, table_readings
    from poker_ai_pro.state import StateTracker

    video, meta, old_logs = inputs
    frame_ids = list(range(first, last+1))
    stamps = [meta[i]["capture_ns"] for i in frame_ids]
    require(all(meta[i]["frame"] == i and meta[i]["source_sha256"] == meta[0]["source_sha256"]
                for i in frame_ids), "metadata_alignment")
    require(all(type(n) is int for n in stamps) and
            all(a < b for a,b in zip(stamps,stamps[1:])), "time_order")
    observations = read((str(video), first, stamps))
    require(len(observations) == len(frame_ids), "decode_count")
    tracker = StateTracker(require_table_id=False, game="classic-squid", ante=3)
    prefix, positions = LivePrefix(3), HandPositions(3)
    live = LiveG54(tmp/"unused.sqlite", "3/6", "classic-squid")
    gap_live = LiveG54(tmp/"unused.sqlite", "3/6", "classic-squid")
    counts, balanced, blocked, simulated = Counter(), [], [], None
    log = tmp/f"{label}_{first}.jsonl"

    def evaluate(runner, source, i, obs, state, seats, path):
        route = source.actions(state, seats)
        folded = source.stack_evidence(state, route, seats)
        result = runner.evaluate(state, tracker=tracker, route=route, folded_stacks=folded,
                                 positions=seats, identities=(), source=meta[i]["source_sha256"],
                                 source_basis="original_video_sha256", frame=i, log_path=path,
                                 scope="audit", observation=obs)
        require(result.get("selected_action") is None, "unexpected_recommendation")
        return result

    for i, obs in zip(frame_ids, observations, strict=True):
        require(obs.capture_ns == meta[i]["capture_ns"] and obs.frame_id == f"desktop:{i}",
                "observation_alignment")
        state = tracker.apply(obs)
        counts[state.status] += 1
        previous = deepcopy(prefix) if simulated is None else None
        prefix.capture(i, obs, state)
        seats = positions.update(table_readings(obs, state))
        if not state.hand_id or state.hero_to_act is not True:
            continue
        result = evaluate(live, prefix, i, obs, state, seats, log)
        snap = result["input_snapshot"]
        replay = snap["replay"]
        audit = replay.get("action_reconciliation87") or {}
        if result["ledger_status"] != "READY":
            require(state.status == "amount_unconfirmed" and audit.get("status") == "blocked",
                    "unexpected_block")
            blocked.append(i)
            continue
        require(i in old_logs, "no_previous_ledger")
        old = old_logs[i]["input_snapshot"]
        require(action_keys(replay) == action_keys(old["replay"]) and
                list(state.contributions) == old["state"]["contributions"] and
                replay["blinds"] == old["replay"]["blinds"] and
                state.pot == old["state"]["pot"], "historical_ledger_mismatch")
        require(audit["status"] == "balanced" and audit["difference"] == 0
                and audit["expected_pot"] == audit["displayed_pot"] == state.pot
                and audit["streets"] and all(st["expected"] == st["observed"]
                                             for st in audit["streets"]), "ledger_balance")
        running = audit["ante_total"] + sum(n for _,n in audit["blinds"])
        for action in replay["panel_route"]:
            require(running == action["pot_before"], "pot_before")
            running += action["amount"] or 0
        require(running == state.pot, "replayed_pot")
        balanced.append(dict(frame=i, actions=len(replay["panel_route"]),
                             ante_total=audit["ante_total"], blinds_total=sum(a[1] for a in audit["blinds"]),
                             action_total=audit["action_total"], expected_pot=audit["expected_pot"],
                             displayed_pot=audit["displayed_pot"], difference=audit["difference"],
                             all_seats_equal=True, prior_ledger_matches=True))
        if previous and previous.hand == state.hand_id and previous.rows and len(balanced) >= 2:
            # Inject only a timestamp break in a copy. Keep all actual chips,
            # ribbons, seats and hand unchanged. The positive control just bound.
            stamp = previous.rows[-1]["capture_ns"] + tracker.ttl_ns
            discontinuous = replace(obs, capture_ns=stamp)
            previous.capture(i, discontinuous, state, ttl_ns=tracker.ttl_ns)
            require(previous.blocked_reason and previous.actions(state, seats)[0].kind=="unknown",
                    "did_not_reject_same_hand_gap")
            rejected = evaluate(gap_live, previous, i, discontinuous, state, seats, tmp/"negative.jsonl")
            require(rejected["ledger_status"] != "READY" and
                    rejected["input_snapshot"]["replay"]["action_reconciliation87"]["status"]=="blocked",
                    "gap_ledger_bound")
            simulated = dict(frame=i, injected=True, delta_ns=tracker.ttl_ns,
                             original_ready=True, same_hand=True, unknown_action=True,
                             ledger_blocked=True, selected_action=False)
    require(bool(balanced), "no_ready_frames")
    if len(balanced) >= 2:
        require(simulated is not None, "negative_control_missing")
    return dict(source=label.upper(), first=first, last=last, decoded=len(observations),
                sha256_checked=True, timestamps_aligned=True, state_counts=dict(counts),
                action_reconciliation87=balanced, blocked_frames=blocked, same_hand_gap=simulated)


def main():
    parser = ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    require(__debug__, "replay_source_assertions_disabled")
    sys.path.insert(0, str(args.project.resolve()))
    from replay60 import paths, cv2
    cv2.setNumThreads(1)
    windows = [("b",125,131),("a",457,464)]
    if args.partial:
        windows.append(("a",399,408))
    with TemporaryDirectory(prefix="chain88_") as directory:
        sources = {key:paths(args.source_root, key) for key in ("a","b")}
        rows = [check_window(sources[label], label, first, last, Path(directory))
                for label, first, last in windows]
    # The two control windows must yield multiple consecutive, complete ledgers.
    for row in rows[:2]:
        ids = [item["frame"] for item in row["action_reconciliation87"]]
        require(len(ids) >= 2 and ids == list(range(ids[0],row["last"]+1)), "control_continuity")
    require(all(r["same_hand_gap"] for r in rows[:2]), "missing_gap_check")
    print(json.dumps(dict(status="passed", decoded=sum(r["decoded"] for r in rows),
                          balanced=sum(len(r["action_reconciliation87"]) for r in rows),
                          gap_controls=sum(bool(r["same_hand_gap"]) for r in rows),
                          windows=rows), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Do not leak source paths, player labels, cards or log records on failure.
        code = str(exc) if isinstance(exc, AuditError) else type(exc).__name__
        print(json.dumps(dict(status="failed", reason=code)))
        sys.exit(1)
