from dataclasses import replace
from fractions import Fraction
import unittest

from poker_ai_pro.calibration import Calibration, CalibrationError, NATIVE_LAYOUT
from poker_ai_pro.capture import CaptureError, decode_png, monotonic_ns
from poker_ai_pro.input_size import TARGET_SIZE
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import demo
from poker_ai_pro.offline_review.panel import display_text, json_text, panel_payload, scenario_at
from poker_ai_pro.offline_review.review import FRESH_NS, review_frame
from poker_ai_pro.state import StateTracker

from io import BytesIO
from PIL import Image


class OfflinePanelTests(unittest.TestCase):
    def setUp(self):
        self.tracker = StateTracker()
        self.tracker.apply(demo.observation(0, 0))
        self.observation = demo.observation(1, 100_000_000)
        self.state = self.tracker.apply(self.observation)
        self.scenario = demo.scenario()
        self.good = self.assess()
        self.assertEqual(self.good.candidates, (("call",), ("fold",)))

    def assess(self, **changes):
        args = dict(observation=self.observation, state=self.state, scenario=self.scenario,
                    source_hash="synthetic", index=1, received_ns=100, now_ns=101)
        return review_frame(**(args | changes))

    def update(self, key, field):
        return replace(self.observation, fields=self.observation.fields | {key: field})

    def blocked(self, review, reason):
        # The same renderer receives a complete replacement, including the empty ranking.
        self.assertTrue(panel_payload(self.observation, self.state, self.good)["analysis"]["candidate_order"])
        payload = panel_payload(self.observation, self.state, review)
        self.assertIn(reason, payload["status"]["reason"])
        self.assertEqual(payload["analysis"]["candidate_order"], ())
        self.assertFalse(payload["analysis"]["ranking_visible"])
        rendered = display_text("analysis", payload)
        self.assertIn("Candidate order withheld", rendered)
        self.assertNotIn("Candidate order   call", rendered)
        self.assertFalse(payload["status"]["live_advice"])

    def test_demo_values_ledger_and_determinism(self):
        payload = panel_payload(self.observation, self.state, self.good)
        self.assertEqual(payload["status"]["call_cost"], 12)
        self.assertEqual(payload["status"]["wagers"]["seat.2.bet"]["value"], 12)
        self.assertEqual([row.net_ev for _, row in self.good.scenarios[0][1]], [Fraction(17, 2), 0])
        self.assertEqual(self.good, self.assess())
        self.assertIn('"exact": "17/2"', json_text(payload))

    def test_occluded_card_clears_ranking(self):
        self.blocked(self.assess(observation=self.update("hero.1", Field(reason="covered_or_animating"))),
                     "covered_or_animating")

    def test_suspicious_selected_amount_uses_same_display_and_changes_call(self):
        frame = self.update("seat.2.bet", Field(15, .4, reason="low_confidence"))
        frame.fields["pot.total"] = Field(33, .4, reason="low_confidence")
        review = self.assess(observation=frame)
        payload = panel_payload(frame, self.state, review)
        self.assertTrue(review.candidates)
        self.assertEqual(review.provisional, ("pot.total", "seat.2.bet"))
        self.assertEqual(payload["table_readings"]["seats"][1]["bet"]["value"], 15)
        self.assertEqual(payload["table_readings"]["table"]["pot.total"]["value"], 33)
        self.assertEqual(payload["status"]["call_cost"], 15)
        self.assertEqual(dict(review.ledger)["current_entries"][-1].amount, 15)
        self.assertEqual(review.scenarios[0][1][0][0].amount, 15)
        self.assertIn("基于当前读数", display_text("analysis", payload))
        self.assertIn("2号位下注", display_text("analysis", payload))

    def test_unselected_wager_conflict_and_missing_are_distinct(self):
        frame = self.update("seat.2.bet", Field(reason="seat_amount_unreconciled"))
        frame.fields["seat.2.bet_candidate"] = Field(36, .79)
        review = self.assess(observation=frame)
        self.assertEqual(review.conflicts, ("seat.2.bet",))
        self.assertIsNone(review.inputs.value("seat.2.bet"))
        self.blocked(review, "field_unconfirmed")
        frame.fields.pop("seat.2.bet_candidate")
        frame.fields["pot.total"] = Field(reason="amount_not_reconciled")
        review = self.assess(observation=frame)
        self.assertEqual(review.missing, ("pot.total", "seat.2.bet", "call_cost"))
        self.blocked(review, "amount_not_reconciled")

    def test_separate_digit_candidate_only_selected_if_exactly_reconciled(self):
        frame = self.update("seat.2.bet", Field(reason="seat_amount_unreconciled"))
        frame.fields["seat.2.bet_candidate"] = Field(12, .68)
        frame.fields["pot.collected"] = Field(18, .65)
        review = self.assess(observation=frame)
        self.assertTrue(review.candidates)
        self.assertEqual(review.inputs.fields["seat.2.bet"].source, "visible_digits")
        self.assertEqual(review.provisional, ("pot.collected", "seat.2.bet"))
        frame.fields["pot.collected"] = Field(17, .65)
        self.assertEqual(self.assess(observation=frame).conflicts, ("seat.2.bet",))

    def test_current_squid_input_is_used_or_flagged(self):
        frame = self.update("squid.remaining", Field(0, .4))
        review = self.assess(observation=frame)
        self.assertIn("squid.remaining", review.provisional)
        self.assertEqual(review.inputs.value("squid.remaining"), 0)
        frame.fields["squid.remaining"] = Field(1, .8)
        review = self.assess(observation=frame)
        self.assertEqual(review.conflicts, ("squid.remaining",))
        self.blocked(review, "squid_context_conflict")

    def test_other_table_and_wrong_source(self):
        self.blocked(self.assess(observation=self.update("table_id", Field("OTHER", .99))), "wrong_table")
        self.blocked(self.assess(source_hash="OTHER"), "scenario_not_bound_to_current_frame")

    def test_expired_or_reordered_result(self):
        self.blocked(self.assess(now_ns=100+FRESH_NS), "expired_or_stale_frame")
        self.blocked(self.assess(state=replace(self.state, evidence="previous-frame")), "expired_or_stale_frame")

    def test_layout_loss_and_no_history(self):
        self.blocked(self.assess(observation=replace(self.observation, status="layout_mismatch")),
                     "layout_mismatch")
        self.blocked(self.assess(scenario=None), "no_bound_hand_ledger")

    def test_frame_switch_never_reuses_previous_hand_scenario(self):
        collection = {"source_sha256": "synthetic", "frames": {"1": self.scenario}}
        self.assertTrue(self.assess(scenario=scenario_at(collection, 1)).candidates)
        self.assertIsNone(scenario_at(collection, 2))
        self.blocked(self.assess(scenario=scenario_at(collection, 2)), "no_bound_hand_ledger")

    def test_flop_can_compute_explicit_checkdown_without_known_future_cards(self):
        data = self.scenario
        extras = data["candidates"]["call"][0]["extras"]
        del data["candidates"]
        data.update(range_model=True, assume_checkdown=True, extras=extras,
                    showdown={"2": ["Ts", "8s"]})
        data["policies"][0]["odd_chips"] = "clockwise_after_button"
        result = self.assess()
        self.assertTrue(result.candidates)
        self.assertEqual(result.ranges[0]["combos"], 1081)
        self.assertIn("256 fixed-seed", dict(result.ledger)["range_ev_assumption"])
        data["showdown"] = {"2": ["As", "Ad"]}
        self.assertEqual(result, self.assess())

    def test_visible_call_price_is_available_without_bound_ev_or_hero_cards(self):
        frame = self.update("hero.1", Field(reason="covered"))
        frame.fields["pot.collected"] = Field(18, .89)
        frame.fields["seat.1.stack"] = Field(100, .9)
        review = self.assess(observation=frame, scenario=None)
        payload = panel_payload(frame, self.state, review)
        self.assertFalse(review.candidates)
        self.assertEqual(payload["status"]["call_cost"], 12)
        self.assertEqual(payload["analysis"]["price"]["gross_equity_if_full_pot_eligible"], Fraction(2, 7))
        frame.fields["seat.2.bet"] = Field(reason="covered")
        self.assertFalse(self.assess(observation=frame, scenario=None).price)
        frame.fields["hero.call_cost"] = Field(12, .85)
        self.assertFalse(self.assess(observation=frame, scenario=None).price)
        frame.fields["seat.2.bet"] = Field(12, .85)
        frame.fields["hero.call_cost"] = Field(15, .85)
        self.assertEqual(dict(self.assess(observation=frame).price)["call_cost"], 12)

    def test_continuous_replay_can_rank_without_name_then_clears_on_missing_amount(self):
        self.assertIsNone(self.state.names[1])
        self.assertTrue(self.assess().candidates)
        for index, reason in ((2, "amount_unconfirmed"), (3, "hero_turn_unconfirmed")):
            with self.subTest(index=index):
                frame = demo.observation(index, index*100_000_000)
                state = self.tracker.apply(frame)
                self.blocked(self.assess(observation=frame, state=state, index=index,
                                         scenario=self.scenario | {"frame": index}), reason)
                if index == 2:
                    review = self.assess(observation=frame, state=state, index=index,
                                         scenario=self.scenario | {"frame": index})
                    self.assertEqual(review.missing, ("seat.2.bet", "call_cost"))
                    self.assertIsNone(dict(review.ledger).get("call_cost"))

    def test_mismatched_ledger(self):
        self.scenario["actions"][0]["amount"] = 6
        self.blocked(self.assess(), "ledger_unconfirmed")

    def test_unknown_rake(self):
        self.scenario["policies"] = [{}]
        self.blocked(self.assess(), "rake_eligibility_unknown")

    def test_rake_rounding_flips_ranking(self):
        floor = self.scenario["policies"][0]
        ceil = floor | {"label": "synthetic ceil", "rounding": "ceil"}
        win, lose = self.scenario["candidates"]["call"]
        win["weight"], lose["weight"] = 8, 19
        self.scenario["policies"].append(ceil)
        review = self.assess()
        self.blocked(review, "candidate_order_changes_across_rules")
        self.assertEqual([values[0][1].net_ev for _, values in review.scenarios],
                         [Fraction(4, 27), Fraction(-4, 27)])

    def test_current_native_is_size_checked_and_calibration_pending(self):
        self.assertEqual(TARGET_SIZE, (831, 1475))
        with self.assertRaisesRegex(CalibrationError, "awaits original tabletop"):
            Calibration.from_size(NATIVE_LAYOUT, *TARGET_SIZE)
        with Image.new("RGB", (900, 1600)) as image, BytesIO() as stream:
            image.save(stream, "PNG")
            with self.assertRaises(CaptureError) as rejected:
                decode_png(stream.getvalue(), "test", 1, monotonic_ns()+2_000_000_000)
        self.assertEqual(rejected.exception.status, "unsupported_size")
        self.assertEqual(rejected.exception.details["expected"], TARGET_SIZE)
        self.assertEqual(Calibration.from_size("legacy-h5-full", 556, 986).content_rect,
                         (0, 0, 556, 986))
