"""Play a controlled river A/B through Tk, with labeled observations instead of OCR."""

import argparse
from argparse import Namespace
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import tkinter as tk

import cv2
import numpy as np

from poker_ai_pro.audit import hash_file
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.panel import Panel, json_text
from poker_ai_pro.poker_math.examples import MAIN_FIRST, SYNTHETIC_EXTRAS
from poker_ai_pro.poker_math.ledger import Action, build_ledger


BOARD = ["2c", "7d", "9h", "Js", "Qc"]
HERO = ["8c", "Tc"]
STACKS = {1: 100, 2: 100}


def wager(street, seat, amount):
    return Action(street, seat, "wager", amount, "incremental")


def record(bet_street):
    actions = [wager("preflop", 1, 3), Action("preflop", 2, "check")]
    lines = [("preflop", actions.copy(), [])]
    for street, end in (("flop", 3), ("turn", 4)):
        moves = [wager(street, 2, 12), wager(street, 1, 12)] if street == bet_street else [
            Action(street, 2, "check"), Action(street, 1, "check")]
        actions.extend(moves)
        lines.append((street, actions.copy(), BOARD[:end]))
    actions.append(wager("river", 2, 12))
    lines.append(("river", actions, BOARD))
    return [line for line in lines for _ in range(2)]


def chips_on_frame(street, actions):
    ledger = build_ledger(STACKS, 1, 2, actions)
    spent = ledger.balances("ante", "blind", "wager")
    refunded = ledger.balances("refund")
    amounts = [sum(entry.amount for entry in ledger.entries if entry.seat == seat
                   and entry.street == street and entry.kind in {"blind", "wager"}) for seat in STACKS]
    return sum(spent.values())-sum(refunded.values()), amounts, {
        seat: STACKS[seat]-spent[seat]+refunded[seat] for seat in STACKS}


def write_video(path, frames, name):
    stream = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2, (640, 360))
    if not stream.isOpened():
        raise RuntimeError(f"Could not write {path}.")
    try:
        for index, (street, actions, board) in enumerate(frames):
            frame = np.full((360, 640, 3), (38, 74, 36), np.uint8)
            pot, amounts, _ = chips_on_frame(street, actions)
            items = (f"CONTROLLED REPLAY {name} | FRAME {index}", f"Board: {' '.join(board)}",
                     f"Hero: {' '.join(HERO)}    Pot: {pot}    Call: {max(amounts)-amounts[0]}",
                     *(f"{move.street}   seat {move.seat}   {move.kind}   {move.amount or ''}" for move in actions))
            for row, item in enumerate(items):
                cv2.putText(frame, item, (20, 30+row*24), cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 1,
                            cv2.LINE_AA)
            stream.write(frame)
    finally:
        stream.release()


class LabeledVision:
    def __init__(self, frames):
        self.frames = frames

    def read(self, image, frame_id, source, stamp):
        index = int(frame_id.rsplit(":", 1)[-1])
        street, actions, board = self.frames[index]
        pot, amounts, stacks = chips_on_frame(street, actions)
        values = {"table_id": "RIVER-FIXTURE", "dealer": 1, "pot.total": pot, "hero.to_act": street == "river",
                  "hero.1": HERO[0], "hero.2": HERO[1], "pot.collected": pot-sum(amounts),
                  "squid.remaining": 0, "squid.seat.1": "absent", "squid.seat.2": "absent"}
        values.update({f"board.{i+1}": card for i, card in enumerate(board+[False]*(5-len(board)))})
        for seat in range(1, 10):
            values[f"seat.{seat}.bet"] = amounts[seat-1] if seat <= 2 else 0
            values[f"seat.{seat}.occupied"] = seat <= 2
            values[f"seat.{seat}.stack"] = stacks.get(seat)
        return Observation(frame_id, source, stamp, "controlled", {
            key: Field(value, .99, reason="controlled_video_annotation") for key, value in values.items()})


def scenario(digest, actions, win_weight=None, lose_weight=None):
    def branch(label, opponent, move, weight):
        return dict(label=label, weight=weight, board=BOARD, holes={"1": HERO, "2": opponent},
                    actions=[asdict(move)], extras=[asdict(account) for account in SYNTHETIC_EXTRAS])
    call = wager("river", 1, 12)
    result = {"source_sha256": digest, "frame": 7, "table": "RIVER-FIXTURE", "dealer": 1, "range_model": False,
            "hero_seat": 1, "hero_cards": HERO, "board": BOARD, "stacks": STACKS,
            "small_blind": 1, "big_blind": 2, "actions": [asdict(action) for action in actions],
            "squid_context": {"squid.remaining": 0}, "policies": [asdict(MAIN_FIRST)]}
    if win_weight is not None and lose_weight is not None:
        result["candidates"] = {"call": [branch("hero_wins", ["Ad", "Ah"], call, win_weight),
                                    branch("hero_loses", ["Kh", "Th"], call, lose_weight)],
                           "fold": [branch("fold", ["Kh", "Th"], Action("river", 1, "fold"), 1)]}
    return result


def run(path, frames, weights, *, model=None):
    digest = hash_file(path)
    model = scenario(digest, frames[-1][1], *weights) if model is None else model
    root = tk.Tk()
    args = Namespace(demo=False, replay_cues=False, layout="h5-831", templates=None, tesseract=None,
                     path=path, start=0, step=1, identity_db=None)
    panel = Panel(root, args, model, digest)
    panel.vision = LabeledVision(frames)
    try:
        root.wait_visibility()
        for _ in frames:
            assert panel.advance()
            root.update()
        payload = panel.latest
        used = payload["ledger"]["current_entries"]
        options = payload["analysis"]["scenario_values"][0][1]
        info = {value.action: {"net_ev": value.net_ev, "branches": value.branches} for _, value in options}
        ledger_text = panel.tabs["ledger"].get("1.0", "end-1c")
        for street in ("preflop", "flop", "turn", "river"):
            assert f'"street": "{street}"' in ledger_text
        return {"frame": payload["analysis"]["input_frame"], "source_sha256": digest,
                "board": BOARD, "hero": HERO, "pot": payload["status"]["pot"],
                "call_cost": payload["status"]["call_cost"], "current_entries": used,
                "opponent_actions": [entry for entry in used if entry.seat == 2],
                "values": info, "rank": payload["analysis"]["candidate_order"],
                "history_references": payload["analysis"]["history_references"],
                "route": payload["analysis"]["action_route"], "ranges": payload["analysis"]["opponent_ranges"],
                "analysis_widget": panel.tabs["analysis"].get("1.0", "end-1c")}
    finally:
        panel.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    route = {}
    for name, street in (("A", "flop"), ("B", "turn")):
        frames = record(street)
        clip = args.output/f"river_{name}.mp4"
        write_video(clip, frames, name)
        route[name] = clip, frames
    a, b = (run(*route[name], (1, 1)) for name in ("A", "B"))
    manual = run(*route["A"], (1, 9))
    assert (a["board"], a["pot"], a["call_cost"]) == (b["board"], b["pot"], b["call_cost"])
    assert a["opponent_actions"] != b["opponent_actions"]
    assert a["values"] == b["values"] and a["rank"] == b["rank"]
    assert manual["values"]["call"]["net_ev"] != a["values"]["call"]["net_ev"]
    data = {"method": "synthetic MP4 with annotated observations, real decode/Tk/ledger/EV; no OCR",
            "same_weights": {"A": a, "B": b}, "manual_weights_A": manual,
            "elapsed_seconds": round(perf_counter()-started, 2)}
    (args.output/"results.json").write_text(json_text(data)+"\n", encoding="utf-8")
    print(json.dumps({"pot": a["pot"], "call": a["call_cost"], "A": str(a["values"]["call"]["net_ev"]),
                      "B": str(b["values"]["call"]["net_ev"]), "A_manual": str(manual["values"]["call"]["net_ev"])}))


if __name__ == "__main__":
    main()
