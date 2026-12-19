"""Audit visually labeled hand boundaries on a local recording."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
from PIL import Image

from poker_ai_pro.audit import hash_file
from poker_ai_pro.history.store import connect
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.observed_route import ObservedRoute
from poker_ai_pro.replay_archive import ReplayArchive
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.state import StateTracker


def extract(video, labels, cache):
    if cache and cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["sha256"] == labels["source_sha256"]:
            return saved["frames"]
    start, end = labels["window"]
    boundaries = [item[key] for item in labels["hands"] for key in ("start", "end")] + [labels["next"]["start"]]
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        w, h, fps = (cap.get(key) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        if [w, h] != labels["size"] or fps != labels["fps"]:
            raise ValueError("Decoded source dimensions or FPS do not match manual labels.")
        vision = ReplayVision("h5-831", None, None, (0, 0, int(w), int(h)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for index in range(start, end+1):
            if not cap.grab():
                raise ValueError(f"Video ended before frame {index}.")
            if index not in (start, end) and index % 5 and not any(abs(index-n) <= 6 for n in boundaries):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Could not retrieve frame {index}.")
            began = perf_counter()
            with Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) as image:
                observation = vision.read(image, f"{video}:{index}", str(video), round(index*1e9/fps))
            frames.append({"index": index, "observation": asdict(observation),
                           "read_ms": (perf_counter()-began)*1000})
    finally:
        cap.release()
    if cache:
        cache.write_text(json.dumps({"sha256": labels["source_sha256"], "frames": frames}), encoding="utf-8")
    return frames


def replay(frames, archive):
    state_tracker, route = StateTracker(), ObservedRoute()
    starts, states = [], []
    known_hands = set()
    for item in frames:
        index, payload = item["index"], item["observation"]
        observation = Observation(**(payload | {"fields": {key: Field(**value) for key, value in
                                                              payload["fields"].items()}}))
        state = state_tracker.apply(observation)
        route.update(observation, state)
        archive.capture(index, observation, state)
        if state.hand_id and state.hand_id not in known_hands:
            known_hands.add(state.hand_id)
            starts.append({"frame": index, "hand_id": state.hand_id, "dealer": state.dealer,
                           "street": state.street, "wager_evidence": [asdict(row) for row in state.wager_evidence],
                           "route": [asdict(row) for row in route.actions]})
        values = {key: observation.fields.get(key, Field()).value for key in
                  ("hand.settlement_banner", "pot.total", "pot.collected", "dealer", "hero.to_act", "table_id")}
        states.append({"frame": index, "hand": state.hand_id, "status": state.status, "street": state.street,
                       "wager_count": len(state.wager_evidence), "route_count": len(route.actions), **values})
    # The prescribed span stops with the next hand in progress.
    return {"starts": starts, "states": states, "archive": archive.events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--unreviewed", action="store_true", help="Exercise pending archives without a review manifest.")
    args = parser.parse_args()
    labels = json.loads(Path("poker_ai_pro_reports/multihand_boundary_labels.json").read_text(encoding="utf-8"))
    if hash_file(args.video) != labels["source_sha256"]:
        raise ValueError("Wrong video for the manual labels.")
    frames = extract(args.video, labels, args.cache)
    review = None if args.unreviewed else Path("poker_ai_pro_reports/history_232726_review.json")
    args_for_archive = args.db, args.video, review, labels["source_sha256"] if review else None
    result = {"manual": labels, "sampled_frames": len(frames), "first": replay(frames, ReplayArchive(*args_for_archive))}
    if args.repeat:
        result["repeat"] = replay(frames, ReplayArchive(*args_for_archive))
    with closing(connect(args.db, read_only=True)) as db:
        result["records"] = [dict(row) for row in db.execute("SELECT id,review_status,raw_json FROM hands ORDER BY id")]
        result["integrity"] = db.execute("PRAGMA integrity_check").fetchone()[0]
        result["foreign_key_errors"] = len(db.execute("PRAGMA foreign_key_check").fetchall())
        result["stat_opportunities"] = [list(row) for row in db.execute(
            "SELECT hand_id,COUNT(*) FROM preflop_opportunities GROUP BY hand_id")]
    for row in result["records"]:
        row["raw"] = json.loads(row.pop("raw_json"))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
