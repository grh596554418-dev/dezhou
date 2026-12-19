"""Import the manually reviewed 232726 replay into the Poker AI Pro history."""

import argparse
import json
from pathlib import Path
from poker_ai_pro.history.reviewed import PLAYER_SEATS, STREETS, KINDS, after, verified_actions as _reviewed
from poker_ai_pro.seat_rules import blind_seats

from poker_ai_pro.audit import hash_file
from poker_ai_pro.history.legacy import mark_candidates
from poker_ai_pro.history.projection import opportunities, store_opportunities
from poker_ai_pro.history.store import audit_event, digest, ensure_player, json_text, resolve, transaction, utc_now


MANIFEST = Path(__file__).with_name("poker_ai_pro_reports") / "history_232726_review.json"


def verified_actions(hand):
    """This legacy importer persists only 3/6/3. Use shared validation."""
    if tuple(hand.get("blinds",(3,6)))!=(3,6) or hand.get("ante",3)!=3:
        raise ValueError("Expected 3/6/3 replay evidence.")
    return _reviewed(hand)


def run(destination, session, dry_run=False, manifest_path=MANIFEST):
    manifest = json.loads(manifest_path.read_text(encoding="ascii"))
    session = session.resolve(strict=True)
    if session.name != manifest["session"]:
        raise ValueError("Session directory does not match reviewed source.")
    video = str(session/"video.mp4")
    files = [session / name for name in ("video.mp4", "events.jsonl", "hands.jsonl")]
    files += [session/"event_frames"/f"event_{index:05d}.png"
              for index in sorted({item for hand in manifest["hands"] for item in hand["shots"]})]
    sources = {str(file): hash_file(file) for file in files}
    reviewed = [verified_actions(hand) for hand in manifest["hands"]]
    report = dict(inserted=0, skipped=0, opportunities=0, nickname_candidates={},
                  duplicate_candidates=0, hands=[], dry_run=dry_run)
    platform = "wepoker"

    with transaction(destination, dry_run=dry_run) as db:
        db.execute("""INSERT INTO sources(locator,sha256,adapter,platform,imported_utc)
                      VALUES(?,?,'reviewed_replay',?,?) ON CONFLICT(platform,locator,sha256) DO NOTHING""",
                   (video, sources[video], platform, utc_now()))
        source_id = db.execute("SELECT id FROM sources WHERE locator=? AND sha256=? AND platform=?",
                               (video, sources[video], platform)).fetchone()[0]
        audit_event(db, "reviewed_capture_sources", {"files": sources, "declared_capture_fps": 10,
                                                     "review_manifest": str(manifest_path.resolve()),
                                                     "review_manifest_hash": hash_file(manifest_path)}, source_id=source_id)
        names = manifest["players"]
        for index, (hand, (actions, refunds)) in enumerate(zip(manifest["hands"], reviewed), 1):
            key = f"replay_{session.name}_{hand.get('number', index):02d}"
            raw = {"review": hand, "observed_names": names, "source_fps": 10,
                   "recorder_session": session.name, "hero_confirmed": None}
            if "hero_seat" in manifest:
                raw["hero_confirmed"] = names[manifest["hero_seat"]-1]
            if "timeline" in manifest:
                raw["timeline_basis"] = manifest["timeline"]
            content = digest([raw, sources[video]])
            previous = db.execute("""SELECT h.id,h.content_hash FROM hands h JOIN sources s ON s.id=h.source_id
                                      WHERE s.platform=? AND (s.locator=? OR s.sha256=?) AND h.external_key=?""",
                                  (platform, video, sources[video], key)).fetchone()
            if previous:
                if previous["content_hash"] != content:
                    raise ValueError(f"Source key conflict for {key}.")
                report["skipped"] += 1
                continue
            settlement = dict(winner_seat=hand["winner"], gross_contested=hand["pot"],
                              returned_unmatched=refunds, poker_payout=hand["payout"],
                              observed_winner_net=hand["net"], showdown=hand.get("showdown", False),
                              observed_gross_payout_difference=hand["pot"]-hand["payout"])
            signature = digest([manifest["table"], sources[video], hand["frames"][0], hand["board"]])
            hand_id = db.execute("""INSERT INTO hands(source_id,external_key,content_hash,legacy_source,
                table_key,timestamp_raw,timestamp_basis,sb,bb,mode,button_seat,board_raw,raw_json,
                dedup_key,settlement_json,review_status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'verified')""",
                (source_id, key, content, session.name, manifest["table"], f"frame:{hand['frames'][0]}",
                 "video_offset", 3, 6, manifest["mode"], hand["button"], ",".join(hand["board"]),
                 json_text(raw), signature, json_text(settlement))).lastrowid
            report["duplicate_candidates"] += mark_candidates(db, hand_id, platform, video, key, signature)
            dealt = PLAYER_SEATS-set(hand.get("undealt", ()))
            sb, bb = blind_seats(hand["button"], dealt)
            positions = {sb: "SB", bb: "BB", hand["button"]: "BTN"}
            for seat, name in enumerate(names, 1):
                if seat not in dealt:
                    continue
                match = resolve(db, platform, name)
                if match["status"] == "ambiguous":
                    report["nickname_candidates"][name] = match["candidates"]
                    player = None
                else:
                    player = match["player_id"] or ensure_player(db, platform, name)
                db.execute("""INSERT INTO roster(hand_id,ordinal,player_id,observed_name,seat,position,dealt,hole_cards_raw)
                              VALUES(?,?,?,?,?,?,1,?)""",
                           (hand_id, seat, player, name, seat, positions.get(seat),
                            ",".join(hand.get("cards", {}).get(str(seat), [])) or None))
            for seq, event in enumerate(actions, 1):
                db.execute("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,amount,raw_amount,
                         amount_semantics,raw_json,provenance) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                           (hand_id, seq, event["player"], event["street"], event["kind"], event["amount"],
                            json_text(event["raw_amount"]), event["semantics"], json_text(event), event["provenance"]))
            for seat, amount in refunds:
                seq += 1
                db.execute("""INSERT INTO events(hand_id,seq,roster_ordinal,street,kind,amount,raw_amount,
                           amount_semantics,raw_json,provenance) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                           (hand_id, seq, seat, actions[-1]["street"], "refund", amount, json_text(amount),
                            "incremental", json_text({"basis": "unmatched_wager_and_payout"}), "inferred"))
            rows, reason = opportunities(dealt, actions, 3, 6)
            store_opportunities(db, hand_id, rows)
            audit_event(db, "reviewed_capture_hand", {"video_frames": hand["frames"], "event_pngs": hand["shots"],
                         "profile_exclusion": reason, "notes": hand.get("notes")}, source_id=source_id,
                        hand_id=hand_id, external_key=key)
            report["opportunities"] += len(rows)
            report["inserted"] += 1
            report["hands"].append(dict(id=hand_id, external_key=key, pot=hand["pot"], winner=names[hand["winner"]-1],
                                        opportunity_exclusion=reason))
        if any(hash_file(Path(path)) != sha for path, sha in sources.items()):
            raise ValueError("Source files changed during import.")
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("History integrity check failed.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--db", type=Path, default=Path("poker_ai_pro_history.sqlite"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    options = parser.parse_args()
    print(json.dumps(run(options.db, options.session, options.dry_run, options.manifest), indent=2))
