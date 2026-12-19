"""Re-run the existing river clips with automatic ranges, then audit a real read-only clip."""

import argparse
from dataclasses import asdict
from pathlib import Path
import json

from poker_ai_pro.audit import hash_file
from poker_ai_pro.inspection import offline_frames
from poker_ai_pro.offline_review.observed_route import ObservedRoute
from poker_ai_pro.offline_review.panel import json_text
from poker_ai_pro.offline_review.ranges import estimate_ranges
from poker_ai_pro.poker_math.examples import SYNTHETIC_EXTRAS
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.state import StateTracker
from verify_river_lines import record, run, scenario


def controlled(source):
    results = {}
    for label, street in (("A", "flop"), ("B", "turn")):
        path = source/f"river_{label}.mp4"
        frames = record(street)
        model = scenario(hash_file(path), frames[-1][1])
        model["range_model"] = True
        model["extras"] = [asdict(account) for account in SYNTHETIC_EXTRAS]
        model["policies"][0]["odd_chips"] = "clockwise_after_button"
        model["actions"] = [item | {"frame": 1 if item["street"] == "preflop" else
                                    3 if item["street"] == "flop" else 5 if item["street"] == "turn" else 7}
                            for item in model["actions"]]
        # Same-street future action, plus actual-showdown-shaped data, must be ignored.
        model["actions"].append({"frame": 8, "street": "river", "seat": 1, "kind": "fold"})
        model["showdown"] = {"2": ["Ah", "As"]}
        results[label] = run(path, frames, None, model=model)
    a, b = results.values()
    assert (a["board"], a["hero"], a["pot"], a["call_cost"]) == (b["board"], b["hero"], b["pot"], b["call_cost"])
    assert a["ranges"][0]["combos"] == b["ranges"][0]["combos"] == 990
    assert a["ranges"][0]["steps"] != b["ranges"][0]["steps"]
    assert a["values"]["call"]["net_ev"] != b["values"]["call"]["net_ev"]
    assert all(row.kind != "fold" for result in (a, b) for row in result["route"])
    return results


def actual(path):
    tracker, observed = StateTracker(), ObservedRoute()
    vision = ReplayVision("h5-831", None, None, (0, 0, 834, 1478))
    states = []
    frames = offline_frames(path, 1000, 5)
    try:
        for index, stamp, image, source, _ in frames:
            if index > 1295:
                image.close()
                break
            with image:
                observation = vision.read(image, f"{source}:{index}", source, stamp)
            state = tracker.apply(observation)
            observed.update(observation, state)
            states.append(state)
    finally:
        frames.close()
    final = next(state for state in reversed(states) if state.hand_id == observed.hand and state.visible_cards)
    movable = sorted({action.seat for action in observed.actions if action.seat and action.seat != 1})
    selected = movable or [seat for seat, occupied in enumerate(final.seats or (), 1) if occupied and seat != 1]
    _, reports = estimate_ranges(final.hero_cards, final.visible_cards, selected, tuple(observed.actions))
    review = json.loads(Path("poker_ai_pro_reports/history_232726_review.json").read_text(encoding="utf-8"))
    turn_reference = next(hand["streets"][2] for hand in review["hands"] if hand["frames"][0] == 1000)
    return {"file": str(path), "hash": hash_file(path), "frames": len(states), "cutoff": final.evidence,
            "streets": sorted({state.street for state in states if state.street}), "board": final.visible_cards,
            "hero_blockers": final.hero_cards, "route": observed.actions, "ranges": reports,
            "reference_turn_only_for_verification": turn_reference,
            "net_ev": None, "net_ev_reason": "observed gaps and no frame-bound settlement hypotheses"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("poker_ai_pro_reports/river_line_check"))
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"controlled": controlled(args.source), "actual": actual(args.video)}
    args.output.write_text(json_text(result)+"\n", encoding="utf-8")
    print("A/B exact combos", [r["ranges"][0]["combos"] for r in result["controlled"].values()])
    print("Actual frames", result["actual"]["frames"], "route items", len(result["actual"]["route"]))


if __name__ == "__main__":
    main()
