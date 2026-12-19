from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro import replay_cues
from poker_ai_pro.base73 import run
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.participation86 import capture, resolve
from tests.spots55 import table


def sample():
    record = table(8, "flop")
    record["ledger_status"] = "READY"
    snapshot = record["input_snapshot"]
    state, replay = snapshot["state"], snapshot["replay"]
    state.update(seats=[True]*9, squid_remaining=6, squid_owners=["absent"]*7+["present"]*2)
    replay.update(game="classic-squid", reviewed_player_ids={"9": 42})
    return record


def frame(record, n, previous=None, *, seat="P9", stamp=None, badge="exposed_squid_head"):
    snapshot = record["input_snapshot"]
    state, replay = snapshot["state"], snapshot["replay"]
    state.update(evidence=f"f{n}", revision=n)
    replay.update(frame=20+n, state_version=n)
    fields = {"surface": Field("table", .95), "seat.9.name": Field(seat, .92),
              "seat.9.not_dealt": Field(True, .91, reason="buy_in_or_approval_overlay_zero_stack"),
              "seat.9.bet": Field(0, .94),
              "squid.remaining": Field(6, .86, reason="squid_icon_contrast_digit")}
    for i, value in enumerate(state["squid_owners"], 1):
        fields[f"seat.{i}.occupied"] = Field(True, .95)
        fields[f"squid.seat.{i}"] = Field(value, .9, reason=badge if value == "present"
                                          else "clear_exposed_squid_area")
    obs = Observation(state["evidence"], "video", stamp or n*500_000_000, "H5", fields)
    lineup = {9: SeatIdentity("P9", "known", 42, "P9")}
    return capture(previous, SimpleNamespace(**state), replay, obs, lineup, set(range(1, 9)))


def resolve_record(record):
    payload = record["input_snapshot"]
    return resolve(SimpleNamespace(**payload["state"]), payload["replay"], range(1, 9), 6)


class Participation86(TestCase):
    def test_nine_round_eight_dealt_keeps_the_pot_at_eight(self):
        record = sample()
        first = frame(record, 1)
        self.assertIsNone(resolve_record(record)[0])
        frame(record, 2, first)
        record = json.loads(json.dumps(record))
        audit = resolve_record(record)[1]
        self.assertEqual(audit["reason"], "nine_round_eight_dealt")
        q = run(record, refine=False, samples=12)
        self.assertEqual(q["baseline"]["squid86"], audit)
        self.assertNotIn(9, q["ranges"])
        self.assertEqual(q["baseline"]["squid79"]["holders"], [8, 9])
        for row in q["baseline"]["squid79"]["rows"]:
            self.assertEqual(row["award"][8], 0)
            self.assertAlmostEqual(row["audit"]["transfer"][8], 36)

    def test_direct_identity_and_binding_required(self):
        for kwargs in (dict(seat="new"), dict(badge="held"), dict(stamp=2_500_000_000)):
            record = sample()
            frame(record, 2, frame(record, 1), **kwargs)
            self.assertIsNone(resolve_record(record)[0])
        record = sample()
        frame(record, 2, frame(record, 1))
        for path, key, value in (("state", "squid_remaining", 5), ("replay", "frame", 23),
                                 ("replay", "source_sha256", "c"*64),
                                 ("replay", "reviewed_player_ids", {"9": 4}),
                                 ("replay", "reviewed_player_ids", {"8": 42, "9": 42}),
                                 ("state", "seats", [True]*8+[None]),
                                 ("state", "contributions", [0]*8+[1]),
                                 ("replay", "actions", [{"seat": 9}])):
            changed = deepcopy(record)
            changed["input_snapshot"][path][key] = value
            self.assertIsNone(resolve_record(changed)[0], key)
        record["input_snapshot"]["replay"]["round_evidence86"]["prior"]["player"] = 12
        self.assertIsNone(resolve_record(record)[0])

    def test_no_guess_from_badges_and_cache_loses_old_suggestion(self):
        record = sample()
        frame(record, 2, frame(record, 1))
        def calculate(source, **options):
            return run(source, refine=False, samples=12)
        with closing(TrainingAdvice(evaluate_tree=calculate)) as ui, TemporaryDirectory() as tmp:
            def render():
                text = ui.update(record)
                if ui.pending:
                    ui.job.result(timeout=10)
                    text = ui.update(record)
                return text
            render()
            self.assertEqual(ui.decision["status"], "ready")
            self.assertIn("八人发牌", ui.profile_text)
            path = Path(tmp)/"training.jsonl"
            ui.log_rendered(path, 22)
            self.assertIn("round_evidence86", json.loads(path.read_text(encoding="utf8")))
            record["input_snapshot"]["replay"].pop("round_evidence86")
            self.assertIn("九人资格未核实", render())
            self.assertEqual(ui.decision["actions"], [])
            record["input_snapshot"]["state"]["squid_remaining"] = 2
            self.assertIn("不符", render())

    def test_soft_ink_rejects_threshold_flicker_but_not_two_changed_digits(self):
        detector = replay_cues.RoomBoundary()
        pixels = np.full((984, 556, 3), 90, np.uint8)
        x, y, _, bottom = replay_cues.ROOM["compact"]
        strip = pixels[y:bottom, x:x+41]
        for j in range(6):
            strip[3:13, 7*j+1:7*j+3] = 138
        digits = np.zeros((6,24,16), np.uint8)
        with patch.object(replay_cues, "room_glyphs", return_value=digits), \
                patch.object(replay_cues, "score_template", return_value=.9):
            self.assertFalse(detector.changed(pixels, "compact"))
            digits[:2] = 255
            strip[:] += 25
            self.assertFalse(detector.changed(pixels, "compact"))
            for j in range(2):
                strip[3:13, 7*j+1:7*j+3] = 115
                strip[3:13, 7*j+4:7*j+6] = 160
                self.assertEqual(detector.changed(pixels, "compact"), j == 1)
            self.assertFalse(detector.changed(pixels, "compact"))
