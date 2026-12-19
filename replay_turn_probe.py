"""Find Zoom11's active action buttons in the supplied WePoker replay layout."""

import argparse
from contextlib import closing
import sqlite3
from pathlib import Path
from time import perf_counter_ns

import cv2


DEFAULT_HISTORY = Path(__file__).resolve().with_name("poker_ai_pro_history.sqlite")


def load_opponents(database, names, blinds, squid, *, live=False):
    """Use verified history profiles for the exact nickname and table format."""
    sb, bb = map(int, blinds.split("/"))
    mode = "classic_squid" if squid else "standard"
    profiles = {}
    if live:
        from poker_ai_pro.history.action_profiles import report
        from poker_ai_pro.live_profiles import reviewed_profile
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        live = live and db.execute("SELECT 1 FROM sqlite_schema WHERE name='opponent_reveals'").fetchone() is not None
        if live:
            db.row_factory = sqlite3.Row
            groups = {row["player_id"]: row for row in report(db, "wepoker", game=(sb, bb, mode), details=True)}
        for name in names:
            matches = db.execute(
                """SELECT id FROM players WHERE platform='wepoker' AND canonical_name=?
                   UNION SELECT player_id FROM aliases WHERE platform='wepoker' AND observed_name=?""",
                (name, name),
            ).fetchall()
            if len(matches) != 1:
                profiles[name] = "Nickname unconfirmed"
                continue
            (player_id,), = matches
            sample = db.execute(
                """SELECT canonical_name, vpip_numerator, vpip_opportunities,
                          pfr_numerator, pfr_opportunities
                   FROM player_profiles
                   WHERE platform='wepoker' AND player_id=? AND sb=? AND bb=? AND mode=?""",
                (player_id, sb, bb, mode),
            ).fetchone()
            group = groups.get(player_id) if live else None
            if group:
                vpip, pfr = (group["metrics"][key] for key in ("vpip", "pfr"))
                label = (f'{group["canonical_name"]} | VPIP {vpip["hits"]}/{vpip["opportunities"]}'
                         f' | PFR {pfr["hits"]}/{pfr["opportunities"]}')
                profiles[name] = reviewed_profile(label, group)
            elif sample is not None:
                canonical, vpip, vpip_count, pfr, pfr_count = sample
                profiles[name] = f"{canonical} | VPIP {vpip}/{vpip_count} | PFR {pfr}/{pfr_count}"
            else:
                profiles[name] = "No sample for this game"
    return profiles


def read_buttons(frame):
    # This capture uses 556 x 984 pixels with Zoom11 in the bottom seat.
    buttons = frame[680:780, 240:409]
    hsv = cv2.cvtColor(buttons, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (90, 155, 155), (120, 255, 255))
    if cv2.countNonZero(blue[:76, :76]) < 2400:
        return None
    return "call available" if cv2.countNonZero(blue[42:, 112:]) > 1100 else "check available"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--database", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--opponent", action="append", default=[], help="Verified replay opponent; repeat as needed.")
    parser.add_argument("--blinds", default="3/6")
    parser.add_argument("--mode", choices=("classic-squid", "standard"), default="classic-squid")
    args = parser.parse_args()
    profiles = load_opponents(args.database, args.opponent, args.blinds, args.mode == "classic-squid")
    for name, profile in profiles.items():
        print(f"{name}: {profile}")
    video = cv2.VideoCapture(str(args.video))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or fps <= 0:
        parser.error("Could not open the video or read its frame rate.")
    frame_index = 0
    previous = None
    timings = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if frame.shape[:2] != (984, 556):
            parser.error("Expected the supplied 556 x 984 replay layout.")
        started = perf_counter_ns()
        action = read_buttons(frame)
        timings.append((perf_counter_ns() - started) / 1_000)
        if action is not None and action != previous:
            print(f"{frame_index / fps:5.1f}s  frame {frame_index:3d}  {action}")
        previous = action
        frame_index += 1
    video.release()
    if timings:
        timings.sort()
        print(f"{frame_index} frames, {fps:g} fps; median button check {timings[len(timings)//2]:.1f} us")


if __name__ == "__main__":
    main()
