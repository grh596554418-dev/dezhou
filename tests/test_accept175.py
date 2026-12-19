"""Portable micro-fixture for the V175 benchmark runner."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import accept175 as a, batch115, bench169, dynamic167, engine121


class TestAccept175(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.archive = cls.root / "frozen.json"
        cls.views = {}
        snapshot = engine121.snapshot

        def remember(view, *args, **kwargs):
            record = snapshot(view, *args, **kwargs)
            cls.views[a.base73.digest(record["input_snapshot"])] = (view, kwargs["dynamic"])
            return record

        with patch.object(engine121, "snapshot", side_effect=remember):
            run = dynamic167.run(seed=2, rounds=1, limit=1, mode="short", engine=True,
                                 bb=4, samples=12, root=cls.root)
        bench169.freeze([run["directory"]], cls.archive)
        cls.cases = bench169.load(cls.archive)

    def test_exact_public_view_and_screen(self):
        for case in self.cases:
            real, (state, slots) = self.views[case["label"]["input_sha256"]]
            restored = a._view(case["record"]["input_snapshot"])
            self.assertEqual(restored, real)
            options = case["label"]["options"]
            self.assertEqual(a.sampling170.screen(real, options, options[0]),
                             a.sampling170.screen(restored, options, options[0]))
            self.assertEqual(state.bb, restored.bb)
            self.assertIn(1, slots)

    def test_matches_ordinary_training_and_fixed_budget(self):
        case = self.cases[0]
        row = a.evaluate(case)
        view, (state, slots) = self.views[row["input_sha256"]]
        for key, resample in (("fixed", False), ("dynamic", True)):
            move, note = dynamic167._engine(view, state, slots, case["seed"], 24, resample=resample)
            self.assertEqual(row[key]["move"], list(move))
            self.assertEqual(row[key]["samples"], note["samples"])
            if resample:
                self.assertEqual(row["review"], note["sampling170"])

    def test_grouped_report(self):
        report = a.run(self.archive)
        count = len(self.cases)
        self.assertEqual(report["summary"]["decisions"], count)
        self.assertEqual(set(report["groups"]["group"]), {"train", "holdout"})
        for values in report["groups"].values():
            self.assertEqual(sum(r["decisions"] for r in values.values()), count)
        self.assertEqual(batch115._digest(batch115.read(self.archive)), report["archive_data_sha256"])
        with self.assertRaises(ValueError):
            a.run(self.archive, workers=0)

    def test_only_original_jams_have_outcomes(self):
        def sample(called, jam, p):
            look = dict(jam=jam, any_continue=p, ms=2.)
            return dict(fixed=look, dynamic=look, review=dict(triggered=False, changed=False),
                        original_jam=called is not None, called=called, hand_seed=3)

        rows = [sample(True, True, .75), sample(False, False, .5),
                sample(True, True, None), sample(None, True, .98), sample(None, False, .1)]
        summary = a._summary(rows)
        self.assertEqual(summary["hands"], 1)
        self.assertEqual(summary["original_jams"], 3)
        score = summary["fixed"]
        self.assertEqual(score["retained_rate"], 2/3)
        self.assertEqual(score["new_rate"], .5)
        self.assertEqual(score["calibration"]["n"], 2)
        self.assertEqual(score["calibration"]["brier"], (.25**2+.5**2)/2)
        self.assertEqual(score["calibration"]["bias"], .125)
        self.assertEqual(score["retained_calibration"]["n"], 1)
        controls = a._summary(rows[-2:])["dynamic"]
        self.assertIsNone(controls["retained_rate"])
        self.assertIsNone(controls["calibration"]["brier"])
        self.assertIsNone(controls["calibration"]["bias"])

    def test_invalid_snapshot_rejected(self):
        raw = deepcopy(self.cases[0]["record"]["input_snapshot"])
        raw["state"]["pot"] += 1
        with self.assertRaises(ValueError):
            a._view(raw)

    def test_third_look_must_be_bound(self):
        moves = [["ALL_IN", 60], ["CALL", 6], ["ALL_IN", 60]]
        looks = [dict(move=move, samples=n) for move, n in zip(moves, (24, 400, 1200))]
        confirm = dict(triggered=True, samples=1200, before=moves[1], after=moves[2])
        review = dict(triggered=True, before=moves[0], after=moves[2], confirm174=confirm,
                      draws=1624, final=1200)
        a._check_looks(looks, review)
        with self.assertRaises(ValueError):
            a._check_looks(looks, dict(review, draws=424))
        with self.assertRaises(ValueError):
            a._check_looks(looks, dict(review, confirm174=dict(confirm, before=moves[0])))
        with self.assertRaises(ValueError):
            a._check_looks(looks[:2], review)
