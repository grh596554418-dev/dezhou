"""Only isolated visibility gaps can be restored without changing raw fields."""
from copy import deepcopy
from unittest import TestCase

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.squid86 import SquidEvidence


ALL = tuple(range(1, 10))


def view(n, covered=(), *, holders=(1, 3, 6), room="522201", button=1, ante=3,
         source="video", layout="h5", opening=True):
    fields = {"surface": Field("table", 1), "table_id": Field(room, .9), "dealer": Field(button, .91),
              "pot.collected": Field(9*ante, .9), "pot.total": Field(12*ante, .9),
              "squid.remaining": Field(8-len(holders), .86, reason="squid_icon_contrast_digit")}
    for i in range(1, 6):
        fields[f"board.{i}"] = Field(False, .9)
    sb, bb = (button-2)%9+1, (button-3)%9+1
    for seat in ALL:
        prefix = f"seat.{seat}."
        fields[prefix+"occupied"] = Field(True, .9)
        fields[prefix+"name"] = Field(f"P{seat}", .91, reason="centered_nickname_template")
        fields[prefix+"bet"] = Field(ante if seat == sb else 2*ante if seat == bb else 0, .9)
        fields[f"squid.seat.{seat}"] = (
            Field(reason="exposed_squid_area_unconfirmed") if seat in covered else
            Field("present", .88, reason="exposed_squid_head") if seat in holders else
            Field("absent", .86, reason="clear_exposed_squid_area"))
    if not opening:
        fields.pop("pot.collected")
    return Observation(f"frame-{n}", source, n*500_000_000, layout, fields)


class Squid86(TestCase):
    def setUp(self):
        self.tracker = SquidEvidence()

    def update(self, obs, hand="video:1", **kwargs):
        prior = deepcopy(obs.fields)
        audit = self.tracker.update(obs, obs.fields["table_id"].value, hand, **kwargs)
        self.assertEqual(obs.fields, prior)
        return audit

    def test_both_limits_without_prior_or_readable_names(self):
        for ante in (2, 3):
            for seat, result in ((1, "present"), (7, "absent")):
                obs = view(1, (seat,), room=None, ante=ante)
                obs.fields.pop("seat.1.name")
                rec = self.update(obs)
                self.assertEqual(rec["owners"][seat-1], result)
                self.assertEqual(rec["reason"], "one_obscured_conservation")
                self.assertEqual(rec["opening_ante"], ante)
                self.assertEqual(rec["recoveries"][0]["raw"]["reason"], "exposed_squid_area_unconfirmed")
                self.assertEqual(rec["recoveries"][0]["source_frame"], obs.frame_id)

    def test_never_infer_more_than_one_from_counter_or_seed_synthetic(self):
        self.update(view(1, (1,)))
        for n, hidden in ((2, (1, 3)), (3, (2, 4))):
            self.assertFalse(self.update(view(n, hidden))["recoveries"])
        obs = view(4, (3,))
        obs.fields["squid.seat.1"] = Field("present", .81, reason="covered_bottom_badge_same_hand_from:1")
        self.assertFalse(self.update(obs)["recoveries"])

    def test_partial_or_inconsistent_participation_fails_closed(self):
        changes = {"pot.collected": 18, "pot.total": 35, "seat.9.bet": 6, "seat.8.bet": 3,
                   "seat.1.occupied": None, "seat.6.occupied": False, "seat.3.not_dealt": True,
                   "dealer": 2, "board.1": "As", "hand.squid_settlement_animation": True,
                   "hand.settlement_banner": True, "surface": "lobby"}
        for key, value in changes.items():
            with self.subTest(key):
                obs = view(1, (5,))
                obs.fields[key] = Field(value, 1)
                self.assertFalse(self.update(obs)["recoveries"])
        for bad in (ALL[1:], (*ALL[1:], 2), [True, *ALL[1:]], 9):
            self.assertFalse(self.update(view(1, (1,)), dealt=bad)["recoveries"])
        self.assertFalse(self.update(view(1, (1,)), ante=2)["recoveries"])
        self.assertFalse(self.update(view(1, (1,), opening=False))["recoveries"])
        rec = self.update(view(1, (1,), opening=False), dealt=ALL)
        self.assertEqual(rec["dealt_basis"], "verified_dealt")
        self.assertEqual(rec["owners"][0], "present")

    def test_counter_and_badge_provenance(self):
        for field in (Field(None), Field(5, .77, reason="pink_counter_digit"),
                      Field(5, .95, reason="last_frame"), Field(3, 1, reason="counter_template"),
                      Field(True, .99, reason="counter_template"), Field(0, .99, reason="counter_template")):
            obs = view(1, (1,))
            obs.fields["squid.remaining"] = field
            self.assertFalse(self.update(obs)["recoveries"])
        for field in (Field("present", .65, reason="exposed_squid_head"), Field(reason="conflict"),
                      Field("absent", .86, reason="exposed_squid_head")):
            obs = view(1, (1,))
            obs.fields["squid.seat.1"] = field
            self.assertFalse(self.update(obs)["recoveries"])

    def test_limp_before_nonblind_hero_requires_every_action_and_matching_limit(self):
        def opening(unit):
            obs = view(1, (1,), button=7, holders=(2, 3), ante=unit)
            obs.fields.update({"hand.action_labels": Field((None, "fold", "call", "fold")+(None,)*5, .86),
                               "hero.to_act": Field(True, .85), "hero.call_cost": Field(2*unit, .82),
                               "seat.3.bet": Field(2*unit, .90), "pot.total": Field(14*unit, .90)})
            return obs
        for unit in (2, 3):
            q = self.update(opening(unit))
            self.assertEqual(q["dealt_basis"], "nine_antes_blinds_and_calls")
            self.assertEqual(q["owners"][0], "absent")
            self.assertEqual(q["opening"]["total"], 14*unit)
            self.assertFalse(self.update(opening(unit), ante=5-unit)["recoveries"])
        for key, val in (("seat.5.bet", 4), ("seat.6.bet", 2), ("pot.collected", 18),
                         ("pot.total", 41), ("hero.to_act", False),
                         ("seat.3.bet", 4), ("hand.action_labels", None)):
            obs = opening(3)
            obs.fields[key] = Field(val, .95)
            self.assertFalse(self.update(obs)["recoveries"])
        for i, label in ((1, None), (2, "raise"), (3, "call"), (7, "fold")):
            obs = opening(3)
            labels = list(obs.fields["hand.action_labels"].value)
            labels[i] = label
            obs.fields["hand.action_labels"] = Field(tuple(labels), .86)
            self.assertFalse(self.update(obs)["recoveries"])
        shifted = opening(3)
        shifted.fields["seat.9.bet"] = Field(6, .9)
        shifted.fields["pot.total"] = Field(48, .9)
        self.assertFalse(self.update(shifted)["recoveries"])

    def test_displayed_identity_room_and_room_change(self):
        for n, expected in ((1, "all_visible"), (2, "same_hand_direct"), (3, "table_or_hand_unconfirmed")):
            obs = view(n, () if n == 1 else (1, 2), room=None)
            obs.fields["identity.table_id"] = Field("333222", .9, reason="room_digits_and_segments")
            if n == 3:
                obs.fields["identity.room_change"] = Field(True, .8)
            self.assertEqual(self.update(obs)["reason"], expected)

    def test_prior_must_be_direct_continuous_same_table_and_roster(self):
        self.update(view(1))
        self.update(view(2, (2,), opening=False))
        rec = self.update(view(3, (1, 2), opening=False))
        self.assertEqual(rec["reason"], "same_hand_direct")
        self.assertEqual(rec["owners"][:2], ("present", "absent"))
        self.assertEqual({r["source_frame"] for r in rec["recoveries"]}, {"frame-1"})
        for bad in (view(2, (1, 2), room="other"), view(2, (1, 2), source="other"),
                    view(2, (1, 2), layout="other"), view(2, (1, 2), room="capture:hash"),
                    view(2, (1, 2), button=9), view(5, (1, 2)), view(1, (1, 2))):
            self.update(view(1))
            self.assertFalse(self.update(bad)["recoveries"])
            self.assertFalse(self.update(view(3, (1, 2)))["recoveries"])
        for name in ("replacement", None, "P3"):
            self.update(view(1))
            obs = view(2, (1, 2))
            obs.fields["seat.2.name"] = Field(name, .95)
            self.assertFalse(self.update(obs)["recoveries"])

    def test_prior_is_not_refreshed_by_recovery_or_used_over_conflict(self):
        self.update(view(1))
        for i in range(2, 26):
            self.assertTrue(self.update(view(i, (1, 2)))["recoveries"])
        self.assertFalse(self.update(view(26, (1, 2)))["recoveries"])
        self.update(view(1))
        self.assertFalse(self.update(view(2, (1, 2), holders=(1, 4, 6)))["recoveries"])
        self.assertFalse(self.update(view(3, (1, 2)))["recoveries"])
        self.update(view(1))
        self.tracker.clear()
        self.assertFalse(self.update(view(2, (1, 2)))["recoveries"])

    def test_adjacent_hands_only_when_restart_impossible(self):
        self.update(view(1))
        rec = self.update(view(2, (1, 2), button=9), "video:2")
        self.assertEqual(rec["reason"], "adjacent_hand_no_rollover")
        self.assertEqual(rec["owners"][:2], ("present", "absent"))
        self.assertFalse(self.update(view(3, (1, 2), button=8), "video:3")["recoveries"])
        for hand, button, opening in (("video:3", 9, True), ("video:2", 8, True), ("video:2", 9, False)):
            self.update(view(1))
            self.assertFalse(self.update(view(2, (1, 2), button=button, opening=opening),
                                         hand, dealt=ALL)["recoveries"])
        self.update(view(1, holders=ALL[:7]))
        self.assertFalse(self.update(view(2, (1, 2), button=9, holders=ALL[:7]), "video:2")["recoveries"])
        self.update(view(1))
        self.assertFalse(self.update(view(2, (1, 2), button=9, holders=(1, 2, 3, 6)),
                                     "video:2")["recoveries"])

    def test_pending_can_only_invalidate_never_seed_or_refresh(self):
        self.assertFalse(self.tracker.pending(view(1), "522201"))
        self.assertIsNone(self.tracker.anchor)
        self.update(view(1))
        prior = deepcopy(self.tracker.anchor), self.tracker.last
        self.assertTrue(self.tracker.pending(view(2, (1,), button=9), "522201"))
        self.assertEqual((self.tracker.anchor, self.tracker.last), prior)
        self.assertTrue(self.update(view(3, (1, 2), button=9), "video:2")["recoveries"])
        for key, value in (("seat.9.name", "new"), ("squid.remaining", None),
                           ("seat.1.occupied", False), ("hand.settlement_banner", True),
                           ("identity.room_change", True), ("table_id", "other"),
                           ("hand.squid_settlement_animation", True), ("squid.seat.3", "absent")):
            self.update(view(1))
            obs = view(2)
            obs.fields[key] = Field(value, .9, reason="clear_exposed_squid_area")
            self.assertFalse(self.tracker.pending(obs, "522201"))
            self.assertIsNone(self.tracker.anchor)
        for obs in (view(2, source="other"), view(5), view(2, layout="other")):
            self.update(view(1))
            self.assertFalse(self.tracker.pending(obs, "522201"))
