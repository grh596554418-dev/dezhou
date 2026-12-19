from pathlib import Path
from types import SimpleNamespace
import unittest

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.identities import SeatIdentities
from poker_ai_pro.offline_review.readouts import StableReadings


class PlaybackReadoutsTests(unittest.TestCase):
    def test_names_survive_ocr_changes_and_clear_only_after_confirmed_departure(self):
        directory = SimpleNamespace(
            path=Path("history.sqlite"), labels={"Alice": 1, "Bob": 2, "Carol": 3},
            players={1: ("Alice", 6), 2: ("Bob", 7), 3: ("Carol", 8)}, search=lambda _: (),
        )
        identities = SeatIdentities(directory)

        def observe(frame, name, occupied=True):
            fields = {"table_id": Field("754058", 1), "surface": Field("table", 1),
                      "seat.1.occupied": Field(occupied, 1), "seat.1.name": Field(name, 1),
                      "seat.2.occupied": Field(True, 1), "seat.2.name": Field("Carol", 1)}
            identities.update(Observation(str(frame), "video", frame, "layout", fields))
            return identities.rows()

        identities.start_playback()
        self.assertEqual(observe(1, "Alice")[0].name, "Alice")
        self.assertEqual(observe(2, "Bob")[0].name, "Alice")
        identities.change(1, 2)
        self.assertEqual(identities.rows()[0].hands, 7)
        self.assertTrue(observe(3, None, False)[0].manual)
        self.assertTrue(observe(4, "Alice")[0].manual)
        observe(5, None, False)
        rows = observe(6, None, False)
        self.assertEqual((rows[0].status, rows[1].name), ("empty", "Carol"))
        observe(7, "Alice")
        self.assertEqual(observe(8, "Alice")[0].name, "Alice")
        identities.change(1, 2)
        identities.start_playback()
        self.assertFalse(observe(9, "Alice")[0].manual)

    def test_confirmed_wager_replaces_only_related_readings(self):
        model = StableReadings()

        def reading(value, frame, status="known"):
            return {"value": value, "status": status, "frame": frame}

        def snapshot(frame, pot, stake, stack):
            return {"frame": frame, "boundary": ("video", "1", "hand", "flop"),
                    "table": {"pot.total": reading(pot, frame), "dealer": reading(1, frame)},
                    "seats": [{"seat": 1, "identity": None, "bet": reading(stake, frame),
                               "stack": reading(stack, frame), "squid": reading(True, frame)}]}

        model.update(snapshot("1", 20, 0, 100))
        held = model.update(snapshot("2", 91, 0, 100))
        self.assertFalse(held["changed"])
        self.assertEqual(held["table"]["pot.total"]["value"], 20)
        self.assertFalse(model.update(snapshot("3", 20, 0, 100))["changed"])
        result = model.update(snapshot("4", 30, 10, 90), ("pot.total", (1, "bet"), (1, "stack")))
        self.assertEqual(result["table"]["dealer"]["frame"], "1")
        self.assertEqual(result["seats"][0]["squid"]["frame"], "1")
        self.assertEqual(result["seats"][0]["stack"]["value"], 90)
        self.assertEqual(result["seats"][0]["bet"]["value"], 10)
        self.assertEqual(result["table"]["pot.total"]["value"], 30)
