"""Desktop roster survives a dynamic reset. No Tk window, capture or DB needed."""
from unittest import TestCase
from unittest.mock import Mock

from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.identities import HistoryDirectory, SeatIdentities
from poker_ai_pro.offline_review.panel import Panel, engine_identities, recording_identities
from poker_ai_pro.offline_review.readouts import StableReadings, TableReadouts
from poker_ai_pro.seat_rules import CLOCKWISE_SEATS


class Cell:
    def __init__(self):
        self.value = ""
        self.changes = 0

    def set(self, value):
        self.value = value
        self.changes += 1

    def get(self):
        return self.value


class View161(TestCase):
    def setUp(self):
        p = self.panel = Panel.__new__(Panel)
        p.desktop = p.playing = True
        p.confirmed_readings = ()
        p.tabs = {}
        p.training_advice = p.expiry_timer = None
        p.clear_training = Mock()
        p.header = p.footer = Mock()
        directory = HistoryDirectory(None)
        directory.players = {1: ("Alice", 42), 2: ("Bob", 8)}
        directory.labels = {"Alice": 1, "Bob": 2}
        p.identities = SeatIdentities(directory, lock_until_restart=True)
        p.identities.start_playback()
        self.frame(1, "Alice")
        view = p.readouts = TableReadouts.__new__(TableReadouts)
        view.seat_order = CLOCKWISE_SEATS
        view.hand_positions = None
        view.stable = StableReadings()
        view.head, view.source, view.advice = Cell(), Cell(), Cell()
        view.values = [[Cell() for _ in range(5)] for _ in range(9)]
        view.buttons = [Mock() for _ in range(9)]
        self.cells = view.values[1]  # internal seat 9 is displayed as seat 2
        self.button = view.buttons[1]

    def frame(self, i, name=None, occupied=True, room="T"):
        fields = {"surface": Field("table", 1), "table_id": Field(room, 1),
                  "seat.9.occupied": Field(occupied, 1),
                  "seat.9.avatar_signature": Field(bytes(range(120)).hex(), 1)}
        if name:
            fields["seat.9.name"] = Field(name, 1)
        self.panel.identities.update(Observation(str(i), "desktop", i, "h5", fields))

    def payload(self, hand=1, state="ok"):
        seats = []
        for seat, identity in enumerate(self.panel.identities.rows(), 1):
            seats.append(dict(seat=seat, identity=identity, reference=dict(metric="M", samples=1),
                              bet=dict(status="known", value=18), stack=dict(status="known", value=97),
                              squid=dict(status="known", value="present")))
        return dict(table_readings=dict(frame=hand, boundary=("desktop", "T", hand, "flop"),
                                        state_status=state, table={}, seats=seats))

    def test_dynamic_resets_never_rewrite_labels_or_hold_amounts(self):
        p = self.panel
        p.write(self.payload())
        self.assertEqual([c.get() for c in self.cells], ["Alice（42手）", "18", "97", "有", "M 1 样本"])
        self.button.configure.assert_called_with(state="normal")
        p.clear("superseded_by_fast_read")
        self.assertEqual([c.get() for c in self.cells], ["Alice（42手）", "—", "—", "—", "—"])
        self.button.configure.assert_called_with(state="disabled")
        p.write(self.payload(2))
        p.write(self.payload(2, "pending"))
        self.assertEqual(self.cells[1].get(), "—")
        self.button.configure.assert_called_with(state="normal")
        outdated = self.payload(2)
        outdated["table_readings"]["current"] = False
        p.write(outdated)
        self.button.configure.assert_called_with(state="disabled")
        evidence = self.payload(3)
        p.write(dict(evidence, status=dict(reason="expired_or_stale_frame")))
        self.assertEqual(evidence["table_readings"]["seats"][8]["bet"]["value"], 18)
        self.assertEqual(self.cells[1].get(), "—")
        self.assertEqual(self.cells[0].changes, 1)
        self.button.configure.assert_called_with(state="disabled")

    def test_manual_change_after_expiry_does_not_revive_a_frame(self):
        p = self.panel
        p.write(self.payload())
        p.clear("expired_or_stale_frame")
        p.identities.change(9, 2)
        p.refresh_identity()
        self.assertEqual([c.get() for c in self.cells], ["Bob（8手）", "—", "—", "—", "—"])
        self.assertIsNone(p.latest)
        self.assertIsNone(p.review_input)
        self.assertTrue(all(row[0].changes == 1 for i, row in enumerate(p.readouts.values) if i != 1))

    def test_quarantine_is_visual_only_then_empty_reseat_and_reset(self):
        p = self.panel
        p.write(self.payload())
        self.frame(2, occupied=False)
        p.write(self.payload())
        self.assertEqual(self.cells[0].get(), "Alice（42手）")
        self.button.configure.assert_called_with(state="disabled")
        self.assertIsNone(engine_identities(p.identities.rows())[8].player)
        self.assertIsNone(recording_identities(p.identities.rows())[8].name)
        self.frame(3, occupied=False)
        p.clear("pending")
        self.assertEqual(self.cells[0].get(), "空座")
        self.frame(4, "Bob")
        self.frame(5, "Bob")
        p.write(self.payload())
        self.assertEqual(self.cells[0].get(), "Bob（8手）")
        self.assertTrue(all(row[0].changes == 1 for i, row in enumerate(p.readouts.values) if i != 1))
        self.frame(6, room="another")
        p.clear("pending")
        self.assertEqual(self.cells[0].get(), "待确认")
        p.stop_capture()
        self.assertEqual(self.cells[0].get(), "—")
        p.identities.start_playback()
        p.clear("pending")
        self.assertEqual(self.cells[0].get(), "—")
