import sqlite3
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.base73 import run
from poker_ai_pro.prebase73 import plan
from poker_ai_pro.sizing76 import diagnostic, fit_size, history_reader, size_context
from tests.spots55 import _build
from tests.test_ranges75 import contrast, posterior


def evidence(context):
    rows = [dict(context, hand=i, at=i, source=i//10, tier=2 if i%2 else 0,
                 bucket=context["bucket"] if i%2 else "up_to_double")
            for i in range(40)]
    return dict(status="PASSED_TO_ENGINE", opportunities=(), modeled_reveals=(),
                sizing76=dict(rows=rows, revealed_raising_hands=len(rows)))


class Sizing(TestCase):
    def test_no_data_no_invented_opening_gradient(self):
        weights = []
        for target, bucket in zip((30, 60, 240, 597),
                                  ("up_to_pot", "up_to_double", "over_double", "effective_all_in")):
            w, audit = posterior(contrast(target), 4)
            weights.append(w)
            step = audit["route"][0]["preflop"]
            self.assertFalse(step["own_raise_size_modeled"])
            self.assertEqual(step["sizing76"]["bucket"], bucket)
            self.assertEqual(step["sizing76"]["status"], "no_profile")
        self.assertTrue(all(x == weights[0] for x in weights))

    def test_validated_size_keeps_all_hands_and_excludes_validation_ids(self):
        context = size_context(30, 6, 597, 36, 6, 0, "UTG", 9)
        item = evidence(context)
        initial = posterior(contrast(30), 4)[0]
        weights, audit = posterior(contrast(30), 4, item=item)
        self.assertEqual(initial.keys(), weights.keys())
        self.assertGreater(min(weights.values()), 0)
        self.assertGreater(weights["Ad", "Ac"], initial["Ad", "Ac"])
        model = audit["route"][0]["preflop"]["sizing76"]
        self.assertEqual(model["status"], "validated")
        self.assertEqual(model["training_ids"], list(range(30)))
        self.assertEqual(model["holdout_ids"], list(range(30, 40)))
        self.assertTrue(all(.75 <= r <= 1.25 for r in model["ratios"]))
        for diff in (dict(role="reraise"), dict(position="CO"), dict(bb=4), dict(active=4)):
            self.assertIsNone(fit_size(dict(context, **diff), item["sizing76"])[0])

    def test_holdout_rejects_unknown_showdowns_future_reviews_and_source_overlap(self):
        context = size_context(30, 6, 597, 36, 6, 0, "UTG", 9)
        for change in (dict(source=3), dict(ready=35), dict(tier=None)):
            history = evidence(context)["sizing76"]
            for row in history["rows"][:30] if "tier" not in change else history["rows"][30:]:
                row.update(change)
            self.assertIsNone(fit_size(context, history)[0])

    def test_reraise_and_effective_cap(self):
        pre = [(4, 30), (5, 90)]
        r = _build("multi", 6, 6, "preflop", dict(preflop=pre), {5: 93})
        context = size_context(90, 30, 90, 57, 6, 1, "HJ", 6)
        _, audit = posterior(r, 5, item=evidence(context))
        result = audit["route"][0]["preflop"]["sizing76"]
        self.assertEqual((result["role"], result["bucket"]), ("reraise", "effective_all_in"))
        self.assertEqual(result["status"], "validated")
        self.assertEqual(size_context(1300, 6, 600, 36, 6, 0, "UTG", 9),
                         size_context(600, 6, 600, 36, 6, 0, "UTG", 9))
        short = _build("short", 6, 6, "preflop", dict(preflop=[(4, 30), (5, 45)]), {5: 48})
        _, audit = posterior(short, 5, item=evidence(context))
        self.assertEqual(audit["route"][0]["preflop"]["sizing76"]["status"], "no_size_choice")

    def test_time_filtered_reader_counts_a_raise_once_and_excludes_missing_seats(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE hands(id, button_seat);
            INSERT INTO hands VALUES(1,NULL);
            CREATE TABLE roster(hand_id, ordinal, player_id, seat, position, stack_start, dealt);
            INSERT INTO roster VALUES(1,1,7,NULL,'BTN',600,1),(1,2,8,NULL,'SB',300,1),(1,3,9,NULL,'BB',400,1);
            CREATE TABLE audits(hand_id, code, created_utc, details_json);
        """)
        row = dict(hand_id=1, raise_seq=3, raiser=1, raise_to=30, increase=24, pot_before=18,
                   raise_number="first", raise_active=3, as_of_julian=10, source_sha256="a"*64,
                   response_order=[dict(position="SB"), dict(position="BB")])
        shown = [dict(hand_id=i, ordinal=1, cards=("As", "Ad"),
                      actions=dict(preflop=[dict(kind="raise", ordinal=1)])) for i in range(12)]
        read = history_reader(db, (3, 6, "standard"), "2026-01-01", "b"*64)
        with patch("poker_ai_pro.sizing76.scan", return_value=[row, row]) as scan:
            sample, = read(7, shown)["rows"]
            scan.assert_called_once_with(None, (3, 6, "standard"), "2026-01-01", "b"*64, connection=db)
        self.assertEqual((sample["tier"], sample["cap"]), (2, 397))
        db.execute("UPDATE roster SET position=NULL WHERE ordinal=2")
        self.assertFalse(read(7, shown)["rows"])

    def test_deep_response_and_short_call_do_not_create_raise_rights(self):
        for hand in (("As", "Ah"), ("7s", "2d")):
            p = plan(hand, position="UTG+1", bb=6, high=597, committed=0, stack=597,
                     pot=633, active=9, callers=0, raises=1, minimum=None, maximum=None,
                     facing=(591, 36, 4), all_in=True)
            self.assertFalse(p["targets"])
            self.assertEqual(p["price76"]["regime"], "deep_all_in")
            self.assertAlmostEqual(p["price76"]["price_fraction"], 597/1230)
            self.assertFalse(p["price76"]["calibrated"])
            self.assertEqual(p["mass"]["fold"] == 0, hand[0][0] == "A")
        r = _build("short", 9, 5, "preflop", dict(preflop=[(4, 597)]), {5: 33})
        d = run(r, refine=False, samples=4)["baseline"]["diagnostic76"]
        self.assertEqual((d["cost"], d["contestable"]), (30, 66))
        self.assertNotEqual(d["regime"], "deep_all_in")

    def test_unusual_open_is_reported_without_changing_weights(self):
        for hand, action, target in ((("As", "Ah"), "CALL", 6), (("7s", "2d"), "RAISE", 48)):
            p = plan(hand, position="BTN", bb=6, high=6, committed=0, stack=597,
                     pot=36, active=3, callers=0, raises=0, minimum=12, maximum=597)
            rows = [dict(action=action, target=target, policy_weight=1., stress_min=0., total_ev=1.)]
            before = rows[0].copy()
            self.assertTrue(diagnostic(p, rows, "B")["prior_disagreement"])
            self.assertEqual(before, rows[0])
            self.assertNotIn("selected", diagnostic(p, rows, "blocked"))
