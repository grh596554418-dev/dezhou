"""Continuous display must not promote old digits to fresh evidence."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.identities import SeatIdentity
from poker_ai_pro.offline_review.readouts import StableReadings, shown, table_readings
from poker_ai_pro.state import StateTracker
from tests.test_poker_ai_pro_stage1 import observation


def snapshot(n, amount=24, player=1, status=None):
    def reading(value):
        return dict(value=value, frame=str(n),
                    status=status or ("known" if value is not None else "unknown"))
    identity = SeatIdentity(status="known", player=player)
    return dict(frame=str(n), capture_ns=n*500_000_000, surface="table",
                boundary=("video", "room", "hand", "flop"), occupied=(True,),
                table={k: reading(amount) for k in ("pot.total", "pot.collected", "hero.call_cost")},
                seats=[dict(seat=1, identity=identity, bet=reading(amount),
                            stack=reading(amount), squid=reading("present"))])


def money(readings):
    return [*readings["table"].values(), readings["seats"][0]["bet"], readings["seats"][0]["stack"]]


class Stale83(TestCase):
    def setUp(self):
        self.model = StableReadings()
        self.model.update(snapshot(1))

    def test_hold_explicitly_for_one_distinct_frame_then_discard(self):
        missing = snapshot(2, None)
        for _ in range(3):
            held = self.model.update(missing)
            for field in money(held):
                self.assertEqual((shown(field), field["frame"]), ("24（上帧）", "1"))
        self.assertTrue(all(f["value"] is None for f in money(missing)))
        for n in (3, 4, 5):
            self.assertEqual({shown(f) for f in money(self.model.update(snapshot(n, None)))}, {"待确认"})
        self.model.update(snapshot(6, 27))
        self.assertEqual({shown(f) for f in money(self.model.update(snapshot(7, 27)))}, {"27"})

    def test_recovered_or_repeated_known_value(self):
        self.model.update(snapshot(2, None))
        self.assertEqual({shown(f) for f in money(self.model.update(snapshot(3)))}, {"24"})
        for _ in range(3):
            self.assertEqual({shown(f) for f in money(self.model.update(snapshot(4, 25)))}, {"24"})
        self.assertEqual({shown(f) for f in money(self.model.update(snapshot(5, 26)))}, {"26（可疑）"})
        self.assertEqual({shown(f) for f in money(self.model.update(snapshot(6, 26)))}, {"26"})

    def test_unconfirmed_digits_never_keep_prior_value_alive(self):
        self.model.update(snapshot(2, 77, status="provisional"))
        now = self.model.update(snapshot(3, 78, status="provisional"))
        self.assertEqual({shown(f) for f in money(now)}, {"78（可疑）"})
        self.assertEqual({shown(f) for f in money(self.model.update(snapshot(4, None)))}, {"待确认"})

    def test_conflict_or_invalid_amount_cannot_be_confirmed_or_labelled_as_ledger(self):
        for item in (snapshot(2, status="conflict"), snapshot(2, -1), snapshot(2, True),
                     dict(snapshot(2), money_conflict="unbalanced")):
            self.model.update(snapshot(1))
            item["seats"][0]["bet"]["prior_contribution"] = {"amount": 42}
            original = deepcopy(item)
            result = self.model.update(item, ("pot.total", (1, "bet"), (1, "stack")))
            self.assertEqual({shown(f) for f in money(result)}, {"冲突"})
            self.assertNotIn("prior_contribution", result["seats"][0]["bet"])
            self.assertEqual(original, item)

    def test_boundaries_and_capture_gaps_even_when_amount_matches(self):
        for index, value in enumerate(("other", "different", "new", "turn")):
            now = snapshot(2, None)
            self.model.update(snapshot(1))
            boundary = list(now["boundary"])
            boundary[index] = value
            now["boundary"] = tuple(boundary)
            self.assertEqual({shown(f) for f in money(self.model.update(now))}, {"待确认"})
        for frame in (0, 5):
            self.model.update(snapshot(1))
            self.assertEqual({shown(f) for f in money(self.model.update(snapshot(frame, None)))}, {"待确认"})
        self.model.update(dict(snapshot(1), valid_until_ns=1_000_000_000))
        self.assertEqual({shown(f) for f in money(self.model.update(snapshot(2, None)))}, {"待确认"})
        self.assertEqual(self.model.update(dict(snapshot(3), valid_until_ns=1_500_000_000)), {})

    def test_direct_replacement_vacancy_and_same_frame_manual_change(self):
        for item in (snapshot(2, None, player=2), snapshot(1, None, player=2),
                     dict(snapshot(2, None), occupied=(False,))):
            self.model.update(snapshot(1))
            seat = self.model.update(item)["seats"][0]
            self.assertEqual((shown(seat["bet"]), shown(seat["stack"])), ("待确认", "待确认"))
        for frame, name in ((1, "A"), (2, "B")):
            item = snapshot(frame, 42 if frame == 1 else None)
            item["seats"][0].update(identity=None, name=dict(status="known", value=name))
            seat = self.model.update(item)["seats"][0]
        self.assertEqual(shown(seat["bet"]), "待确认")

    def test_tracker_conflict_stale_evidence_and_settlement(self):
        tracker = StateTracker(require_table_id=False)
        tracker.apply(observation(1))
        now = observation(2)
        now.fields["pot.collected"] = Field(1, 1)
        state = tracker.apply(now)
        result = self.model.update(table_readings(now, state))
        self.assertEqual(shown(result["table"]["pot.total"]), "冲突")
        for bad in (table_readings(observation(3), state),
                    table_readings(now, replace(state, status="hand_settled")),
                    table_readings(replace(now, status="capture_failed"), state),
                    dict(snapshot(2), surface="lobby"), {}):
            self.model.update(snapshot(1))
            self.assertEqual(self.model.update(bad), {})
            self.assertFalse(self.model.accepted)
            self.assertFalse(self.model.pending)
