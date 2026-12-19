"""Reproduce the reviewed seat departure from the original event screenshots."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from poker_ai_pro.audit import hash_file
from poker_ai_pro.history.store import connect
from poker_ai_pro.observation import Field
from poker_ai_pro.replay_archive import ReplayArchive
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.state import StateTracker


def verify(session):
    if session.name != "20261202_003914":
        raise ValueError("Select the reviewed 003914 recording.")
    timeline = session / "events.jsonl"
    times = {entry["index"]: entry["t"] for entry in
             (json.loads(line) for line in timeline.read_text(encoding="utf-8-sig").splitlines())}
    vision = ReplayVision("h5-831", None, None, None)
    outcome = {"inputs": {}, "frames": [], "archive": []}
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "replay.sqlite"
        for repeat in range(2):
            # The PNG event timeline is sparse. The reviewed span is one known hand.
            tracker = StateTracker(ttl_ns=12_000_000_000)
            archive = ReplayArchive(db, timeline)
            for index in range(124, 128):
                path = session / "event_frames" / f"event_{index:05}.png"
                with Image.open(path) as image:
                    observation = vision.read(image, str(path), str(timeline), round(times[index]*1e9))
                room = observation.fields.get("table_id", Field()).value
                if room not in (None, "291076") or observation.fields["dealer"].value != 1:
                    raise ValueError("Screenshot conflicts with the reviewed table or dealer.")
                # The source-bound review identified table 291076 in the adjacent video.
                observation = replace(observation, fields=observation.fields | {
                    "table_id": Field("291076", .99, reason="reviewed_same_table_video_frames_7512_and_7586")})
                state = tracker.apply(observation)
                archive.capture(index, observation, state)
                if not repeat:
                    outcome["inputs"][str(path)] = hash_file(path)
                    outcome["frames"].append({
                        "event": index, "current": observation.fields["seat.8.bet"].value,
                        "occupied": observation.fields["seat.8.occupied"].value,
                        "pot": state.pot, "street_amounts": state.contributions,
                        "departed": [asdict(entry) for entry in state.absent_contributions],
                    })
            archive.finish()
            outcome["archive"].extend(archive.events)
        with closing(connect(db, read_only=True)) as reader:
            saved, = reader.execute("SELECT review_status,raw_json FROM hands").fetchall()
            pending = json.loads(saved["raw_json"])
            entry, = pending["observations"][-1]["departed_contributions"]
            outcome["persisted_contribution"] = entry
            outcome["profile_rows"] = reader.execute("SELECT count(*) FROM player_profiles").fetchone()[0]
        assert saved["review_status"] == "pending"
        assert entry["seat"] == 8 and entry["amount"] == 6 and entry["frame"].endswith("event_00126.png")
        assert outcome["frames"][-1]["current"] is None
        assert outcome["frames"][-1]["pot"] == 204
        assert [entry["result"] for entry in outcome["archive"]] == ["inserted", "duplicate_skipped"]
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.session.resolve()), indent=2))
