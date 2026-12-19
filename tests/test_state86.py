"""State transition, original field, reader, ledger and strategy evidence continuity."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.base73 import run
from poker_ai_pro.live_g54 import LiveG54, LivePrefix
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import squid_ui79
from poker_ai_pro.offline_review.readouts import HandPositions, StableReadings, shown, table_readings
from poker_ai_pro.offline_review.unified69 import ranked
from poker_ai_pro.state import StateTracker
from tests.test_squid86 import view


def action(n, covered=True):
    # Same public information as the reviewed B126 window.
    obs = view(n, (1,) if covered else (), holders=(2, 3), button=7, room=None)
    fields = obs.fields
    fields.update({"hero.to_act": Field(True, .9), "hero.call_cost": Field(6, .9),
                   "hero.1": Field("Qc", .9), "hero.2": Field("Kh", .9),
                   "pot.total": Field(42, .9), "seat.3.bet": Field(6, .9),
                   "hand.action_labels": Field((None, "fold", "call", "fold") + (None,)*5, .9)})
    for i, stack in enumerate((1185, 2334, 1256, 1188, 2391, 1128, 87, 1182, 1185), 1):
        fields[f"seat.{i}.stack"] = Field(stack, .9)
    fields["squid.seat.1"] = (Field(reason="bottom_badge_covered_by_controls") if covered
                              else Field("absent", .86, reason="visible_bottom_avatar_badge"))
    return obs


class State86(TestCase):
    def test_opening_call_ledger_uses_current_proof_and_preserves_raw(self):
        tracker = StateTracker(require_table_id=False, game="classic-squid", ante=3)
        prefix, positions = LivePrefix(), HandPositions(3)
        for i, obs in enumerate((action(125, False), action(126)), 125):
            original = deepcopy(obs.fields)
            state = tracker.apply(obs)
            self.assertEqual(original, obs.fields)
            prefix.capture(i, obs, state)
            readings = table_readings(obs, state)
            seats = positions.update(readings)
        self.assertEqual(state.status, "ok")
        self.assertEqual(state.squid_owners[:3], ("absent", "present", "present"))
        self.assertEqual(tracker.squid_evidence86["dealt_basis"], "nine_antes_blinds_and_calls")
        self.assertEqual(shown(readings["seats"][0]["squid"]), "无（补）")
        self.assertIsNone(readings["seats"][0]["squid"]["raw"]["value"])
        with TemporaryDirectory() as folder:
            path = Path(folder)
            live = LiveG54(path/"unused", "3/6", "classic-squid")
            result = live.evaluate(state, tracker=tracker, route=prefix.actions(state, seats),
                                   positions=seats, identities=(), source="b"*64, frame=126,
                                   log_path=path/"actions.jsonl", scope="desktop", observation=obs)
            self.assertEqual(result["ledger_status"], "READY")
            snap = result["input_snapshot"]
            proof = snap["replay"]["squid_evidence86"]
            self.assertEqual(proof["recoveries"][0]["source_frame"], obs.frame_id)
            self.assertIsNone(snap["replay"]["squid_counter_evidence"]["hero_badge"]["value"])
            calc = run(result, samples=20, refine=False)
            lead = ranked(calc)[1][0]
            display = squid_ui79.build(calc, lead, snap)
            self.assertIn("鱼标已补证", display["summary"])
            self.assertIn("1号未持鱼", display["detail"])
            self.assertIn(obs.frame_id, display["detail"])
            stale = deepcopy(snap)
            stale["state"]["hand_id"] = "another"
            self.assertNotIn("鱼标已补证", squid_ui79.build(calc, lead, stale)["summary"])

    def test_mode_counter_ante_and_expiry(self):
        for game, ante, icon in (("standard", 3, True), ("classic-squid", 2, True), (None, 3, False)):
            tracker = StateTracker(require_table_id=False, game=game, ante=ante)
            for n in (1, 2):
                obs = action(n)
                if not icon:
                    obs.fields["squid.remaining"] = Field(6, .99, reason="unknown")
                state = tracker.apply(obs)
            self.assertIsNone(state.squid_owners[0])
            self.assertFalse((tracker.squid_evidence86 or {}).get("recoveries"))
        tracker = StateTracker(require_table_id=False)
        tracker.apply(action(1))
        state = tracker.apply(action(2))
        self.assertTrue(tracker.squid_evidence86["recoveries"])
        tracker.snapshot(state.valid_until_ns)
        self.assertIsNone(tracker.squid_evidence86)
        self.assertIsNone(tracker.state.squid_owners)

    def test_recovered_badge_disappears_immediately_when_evidence_fails(self):
        tracker = StateTracker(require_table_id=False)
        stable = StableReadings()
        tracker.apply(action(1))
        obs = action(2)
        known = stable.update(table_readings(obs, tracker.apply(obs)))
        self.assertEqual(known["seats"][0]["squid"]["value"], "absent")
        obs = action(3)
        obs.fields["squid.remaining"] = Field()
        unseen = stable.update(table_readings(obs, tracker.apply(obs)))
        self.assertIsNone(unseen["seats"][0]["squid"]["value"])
        self.assertIsNone(tracker.squid_evidence86)

    def test_pending_transition_cannot_hide_a_table_change_or_missing_counter(self):
        for key, value in (("identity.room_change", True), ("table_id", "other"),
                           ("squid.remaining", None), ("hand.squid_settlement_animation", True),
                           ("seat.8.name", "new player")):
            tracker = StateTracker()
            tracker.apply(view(1))
            tracker.apply(view(2))
            changed = view(3, (1, 2), button=9)
            changed.fields[key] = Field(value, .9)
            tracker.apply(changed)
            for n in (4, 5):
                state = tracker.apply(view(n, (1, 2), button=9))
            self.assertEqual(state.squid_owners[:2], (None, None))
            self.assertFalse(tracker.squid_evidence86["recoveries"])

    def test_cross_hand_exact_room_and_timer(self):
        for last, used in ((4, True), (7, False)):
            tracker = StateTracker()
            tracker.apply(view(1))
            tracker.apply(view(2))
            tracker.apply(view(3, (1, 2), button=9))
            tracker.apply(view(last, (1, 2), button=9))
            if tracker.state.hand_id is None:
                tracker.apply(view(last+1, (1, 2), button=9))
            self.assertEqual(bool(tracker.squid_evidence86["recoveries"]), used)
            if used:
                self.assertEqual(tracker.squid_evidence86["reason"], "adjacent_hand_no_rollover")

    def test_counter_deduction_cannot_overrule_a_direct_same_hand_badge(self):
        tracker = StateTracker(require_table_id=False)
        for n in (1, 2, 3):
            obs = action(n, n == 3)
            obs.fields["identity.table_id"] = Field("111111", .9)
            if n == 3:
                obs.fields["squid.seat.2"] = Field("absent", .9, reason="clear_exposed_squid_area")
            state = tracker.apply(obs)
        self.assertIsNone(state.squid_owners[0])
        self.assertEqual(tracker.squid_evidence86["reason"], "holder_conflict")
        self.assertFalse(tracker.squid_evidence86["recoveries"])

    def test_direct_hero_evidence_never_modifies_covered_frame(self):
        for room, expected in (("111111", "absent"), ("222222", None)):
            tracker = StateTracker(require_table_id=False)
            for n in (1, 2, 3):
                obs = action(n, n == 3)
                obs.fields["identity.table_id"] = Field(room if n == 3 else "111111", .9)
                obs.fields.pop("hero.call_cost")
                # Without action labels, current wagers cannot prove the opening.
                obs.fields.pop("hand.action_labels")
                state = tracker.apply(obs)
            self.assertIsNone(obs.fields["squid.seat.1"].value)
            self.assertEqual(state.squid_owners[0], expected)
            if expected:
                self.assertEqual(tracker.squid_evidence86["recoveries"][0]["source_frame"], "frame-2")

