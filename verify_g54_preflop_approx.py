"""Replay-only mathematical approximation of a verified decision JSONL."""
import argparse
import json
from pathlib import Path

from poker_ai_pro.g54_preflop_approx import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="?")
    parser.add_argument("--inventory-cutoff", help="ISO timestamp for formal-library inventory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=30_000)
    parser.add_argument("--history-db", type=Path, default=Path(__file__).with_name("poker_ai_pro_history.sqlite"))
    parser.add_argument("--synthetic-personal-seat", type=int,
                        help="Replace history with a labeled synthetic fixture for this confirmed opponent seat")
    parser.add_argument("--database-ranges", action="store_true")
    args = parser.parse_args()
    if args.inventory_cutoff:
        from poker_ai_pro.history.raise_responses import counts, grouped, reveals, scan
        rows = list(scan(args.history_db,(3,6,"classic_squid"),args.inventory_cutoff,""))
        with args.out.open("x",encoding="utf-8") as output:
            json.dump(dict(totals=counts(rows), groups=grouped(rows), opportunities=rows,
                           opponent_reveals=reveals(args.history_db,rows)),output,ensure_ascii=False,indent=2)
        return
    if args.log is None:
        parser.error("Supply a replay log or --inventory-cutoff")
    record = None
    with args.log.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("ledger_status") == "READY":
                record = row
    if record is None:
        parser.error("No READY ledger found")
    if args.synthetic_personal_seat is None:
        from poker_ai_pro.history.response_models import ResponseModelSession
        result = evaluate(record, samples=args.samples, history_db=args.history_db,
                          model_session=ResponseModelSession(), database_ranges=args.database_ranges)
    else:
        from unittest.mock import patch

        replay = record["input_snapshot"]["replay"]
        player = replay.get("reviewed_player_ids", {}).get(str(args.synthetic_personal_seat))
        if player is None or args.synthetic_personal_seat==replay["hero_seat"]:
            parser.error("Synthetic fixture requires a confirmed opponent seat")
        rows = []
        for size in ("<=half","<=pot",">pot"):
            for owner, actions in ((None, ["fold"]*12+["call"]*5+["raise"]),
                                   (player, ["call"]*10+["raise"]*2)):
                rows.extend(dict(hand_id=-(len(rows)+1),seq=1,player_id=owner,action=action,
                                 active=5,position=None,prior_call=False,raise_number="first",
                                 size=size,depth=None) for action in actions)
        if any(action["kind"]=="raise" for action in replay["panel_route"]):
            parser.error("Synthetic matrix expects an unraised five-player decision")
        with patch("poker_ai_pro.g54_preflop_approx.scan",return_value=rows):
            result = evaluate(record, samples=args.samples, history_db=args.history_db)
        result.update(status="SYNTHETIC_PERSONAL_WIRING_ONLY",
                      synthetic_seat=args.synthetic_personal_seat, synthetic_history=rows)
        assert any(item["personal"]["opportunities"]==12 and item["simulated_uses"]["base"]
                   for item in result["adopted_history"].values())
        assert result["estimates"]["group_history"] != result["estimates"]["base"]
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps({"leading_actions":result["leading_actions"],"guard":result["guard"]}, ensure_ascii=False))


if __name__=="__main__":
    main()
