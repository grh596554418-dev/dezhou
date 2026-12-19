"""Exercise the live recorder and archive on two short, incomplete real clips."""
from contextlib import closing, contextmanager
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import json
import sqlite3

import cv2
from PIL import Image

from poker_ai_pro.history.pending_replays import open_queue
from poker_ai_pro.history.store import connect, transaction
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.offline_review.live_recording import LiveRecording, archive_recording


def check(ok, detail):
    if not ok:
        raise AssertionError(detail)


@contextmanager
def isolated(paths):
    """Allow only the three temporary SQLite files, including read-only URIs."""
    original = sqlite3.connect
    uris = {p.as_uri() + "?mode=ro" for p in paths}

    def guarded(database, *args, **kwargs):
        if str(database) not in uris and Path(database).resolve() not in paths:
            raise AssertionError("Unexpected SQLite destination")
        return original(database, *args, **kwargs)

    with patch.object(sqlite3, "connect", guarded):
        yield


def record(root, scratch, session, start, count=4):
    source = root / "live_recordings" / session / "video.mp4"
    cap = cv2.VideoCapture(str(source))
    try:
        check(cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES, start), "Source unavailable")
        recording = LiveRecording(scratch)
        try:
            for index in range(count):
                check(cap.get(cv2.CAP_PROP_POS_FRAMES) == start + index, "Frame seek mismatch")
                ok, frame = cap.read()
                check(ok, "Incomplete source clip")
                with Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) as rgb:
                    recording.capture(rgb, (index+1)*500_000_000, (SeatIdentity(),)*9)
        finally:
            recording.close()
    finally:
        cap.release()
    video = recording.video
    info = status(video)
    check(info["sealed"] and info["total"] == count and info["stage"] == "sealed", info["stage"])
    for name, key in (("video.mp4", "video_sha256"), ("frames.jsonl", "frames_sha256")):
        check(sha256(video.with_name(name).read_bytes()).hexdigest() == info[key], key)
    return video


def status(video):
    return json.loads(video.with_name("archive82.json").read_text(encoding="utf-8"))


def inspect(paths, archived, queued):
    archive, history, pending = paths
    for path in paths:
        with closing(connect(path, read_only=True)) as db:
            check(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "Integrity failure")
            check(db.execute("PRAGMA foreign_key_check").fetchone() is None, "Broken reference")
    with closing(connect(history, read_only=True)) as db:
        for table in ("hands", "sources", "players", "events", "roster", "preflop_opportunities"):
            check(db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is None, table)
    with closing(connect(archive, read_only=True)) as db:
        rows = db.execute("""SELECT h.id, h.review_status, h.settlement_json, s.sha256
                             FROM hands h JOIN sources s ON s.id=h.source_id""").fetchall()
        check(len(rows) == len(archived) and {r[3] for r in rows} == archived, "Archive changed")
        check(all(r[1] == "pending" and r[2] is None for r in rows), "Unverified hand accepted")
        ids = {r[3]: r[0] for r in rows}
    with closing(connect(pending, read_only=True)) as db:
        rows = db.execute("""SELECT source_sha256,archive_hand_id,reasons_json,evidence_json
                             FROM pending_hands""").fetchall()
        check(len(rows) == len(queued) and {r[0] for r in rows} == queued, "Queue changed")
        reasons = {}
        for digest, key, reason, raw in rows:
            check(key == ids[digest] and json.loads(raw)["sha256"] == digest, "Wrong recording")
            reasons[digest] = json.loads(reason)
            check("end_of_video_without_settlement" in reasons[digest], "Missing interruption")
    return dict(archive=len(archived), pending=len(queued), history=0, reasons=reasons)


def run(root):
    results = []
    with TemporaryDirectory(prefix="archive82-") as tmp:
        scratch = Path(tmp).resolve()
        paths = tuple(scratch / (k+".sqlite") for k in ("archive", "history", "pending"))
        with isolated(paths):
            for path in paths[:2]:
                with transaction(path):
                    pass
            with closing(open_queue(paths[2])):
                pass

            def submit(case, video, archived, queued, *, failure=None, reuse=False):
                trace = []
                before = status(video)
                try:
                    outcome = archive_recording(video, *paths, progress=trace.append)
                except (ValueError, sqlite3.IntegrityError) as exc:
                    if not failure or not isinstance(exc, failure):
                        raise
                    outcome = {"rejected": type(exc).__name__, "error": str(exc)}
                after = status(video)
                stages = [k for k, _ in groupby(item["stage"] for item in trace)]
                check(trace and all(t["attempt"] == before["attempt"] + 1 == after["attempt"]
                                    and 0 <= t["processed"] <= t["total"] == 4 for t in trace), case)
                check(all(after[key] == value for key, value in trace[-1].items()), case)
                if failure:
                    expected = ["validating", "reading", "pending"] if failure is sqlite3.IntegrityError else ["validating"]
                    check(stages == expected + ["failed"] and after["error"]
                          and after["failed_stage"] == expected[-1], (case, stages))
                else:
                    via = [] if reuse else ["reading", "pending", "importing"]
                    check(stages == ["validating", *via, "completed"], (case, stages))
                    check(after["processed"] == 4 and after["error"] is None, case)
                    check(outcome["inserted"] == outcome["skipped"] == 0 and outcome["archived"] == 1
                          and outcome["pending"] == len(queued) and bool(outcome.get("reused")) == reuse, outcome)
                results.append(dict(case=case, attempt=after["attempt"], stages=stages, result=outcome,
                                    counts=inspect(paths, archived, queued)))

            a = "20261208_012240_577d5758"
            b = "20261211_002515_c52b363a"
            first = record(root, scratch, a, 312)
            second = record(root, scratch, b, 991)
            short = record(root, scratch, a, 312, 2)
            one = {status(first)["video_sha256"]}
            both = one | {status(second)["video_sha256"]}
            video = first.read_bytes()
            first.write_bytes(short.read_bytes())
            submit("short_video", first, set(), set(), failure=ValueError)
            # A correctly hashed but shorter MP4 also has to fail the frame-count check.
            manifest = first.with_name("archive82.json")
            altered = status(first)
            altered["video_sha256"] = status(short)["video_sha256"]
            manifest.write_text(json.dumps(altered), encoding="utf-8")
            submit("short_video_matching_hash", first, set(), set(), failure=ValueError)
            first.write_bytes(video)
            restored = status(first)
            restored["video_sha256"] = sha256(video).hexdigest()
            manifest.write_text(json.dumps(restored), encoding="utf-8")
            submit("restored_A", first, one, one)
            submit("repeat_A", first, one, one, reuse=True)
            log = first.with_name("frames.jsonl")
            raw = log.read_bytes()
            log.write_bytes(raw.replace(b"1000000000", b"1000000001", 1))
            check(log.read_bytes() != raw, "Test mutation missing")
            submit("edited_evidence_after_completion", first, one, one, failure=ValueError)
            log.write_bytes(raw)
            submit("restored_evidence_A", first, one, one, reuse=True)

            # A real transaction failure after replay persistence must preserve A.
            with closing(open_queue(paths[2])) as db:
                db.execute("""CREATE TRIGGER interrupt_queue BEFORE INSERT ON pending_hands
                              BEGIN SELECT RAISE(ABORT,'test queue unavailable'); END""")
            submit("queue_failure_B", second, both, one, failure=sqlite3.IntegrityError)
            with closing(open_queue(paths[2])) as db:
                db.execute("DROP TRIGGER interrupt_queue")
            submit("retry_B", second, both, both)
            submit("repeat_B", second, both, both, reuse=True)
    return dict(version=82, clips={a:[312,315], b:[991,994]}, fps=2, identities="unknown",
                tests=results, temporary_files_removed=not scratch.exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    project, report = args.project.resolve(), args.report.resolve()
    if report.suffix.lower() != ".json" or project in report.parents:
        parser.error("Choose an independent JSON output outside the source project.")
    data = run(project)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Passed", len(data["tests"]), "archive checks.", report)
