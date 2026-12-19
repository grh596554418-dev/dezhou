"""The visible asterisk records provenance without supplying recognition data."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from poker_ai_pro.offline_review.panel import Panel
from poker_ai_pro.offline_review.readouts import HandPositions, display_locks219
from poker_ai_pro.state import TableState
from tests import test_readouts186 as ui
from tests.test_view161 import Cell


class Display219(TestCase):
    def setUp(self):
        v = ui.Readouts186()
        v.setUp()
        self.view = v.v
        self.now = 200_000_000
        self.view.enable187(lambda:self.now)
        self.view.hand_positions = HandPositions(3)
        self.view.positions = [Cell() for _ in range(9)]
        p = self.p = Panel.__new__(Panel)
        p.desktop = p.playing = True
        p.readouts = self.view
        p.identities = SimpleNamespace(display_labels=lambda:tuple("abcdefghi"),can_edit=lambda s:False)
        p.training_advice = p.confirmed_readings = ()
        p.tracker = SimpleNamespace()
        self.opening = ui.frame(2)
        self.opening.update(current=True,status="ok",state_status="ok",
                            boundary=("desktop","T","hand","preflop"))
        self.opening["table"]["pot.collected"] = ui.value(27)
        self.opening["table"]["pot.total"] = ui.value(36)
        self.opening["seats"][8]["bet"] = ui.value(3)
        self.opening["seats"][7]["bet"] = ui.value(6)
        self.state = TableState(3,"ok","live:3","T","hand","flop",1,("4h","3s","5d"),("Ah","Kc"),
                                locked219=("hero.1","board.2","dealer"),
                                sources219=(("hero.1","live:2"),("board.2","live:2"),("dealer","live:2")))
        self.raw = ui.frame(3)
        self.raw.update(current=True,status="ok",state_status="ok")
        for key in self.state.locked219:
            self.raw["table"][key] = ui.value(None,"unknown")
        self.raw["table"]["board.1"] = ui.value("4h")
        self.raw["table"]["board.3"] = ui.value("5d")

    def show(self, data, state):
        self.now = data["capture_ns"]
        original = deepcopy(data)
        self.p.tracker.state = state
        self.p._write_readouts(dict(table_readings=data))
        self.assertEqual(original,data)

    def test_preserve_original_ring_and_mark_cards_after_seat_disappears(self):
        self.show(self.opening,None)
        old = self.view.hand_positions.positions.copy()
        self.assertEqual(len(old),9)
        self.raw["occupied"] = (False,)*7+(True,True)
        self.show(self.raw,self.state)
        self.assertEqual(self.view.hand_positions.positions,old)
        self.assertEqual(self.view.positions[0].get(),"BTN*")
        self.assertEqual(self.view.positions[1].get(),"SB")
        self.assertIn("Ah* Kc",self.view.head.get())
        self.assertIn("4h 3s* 5d",self.view.head.get())
        self.assertIn("沿用本手",self.view.source.get())
        for k in self.state.locked219:
            self.assertIsNone(self.view.stable.accepted[k]["value"])
        self.view.hold187(settled=True)
        self.assertNotIn("*",self.view.head.get())
        self.assertEqual(self.view.positions[0].get(),"—")

    def test_no_false_position_seed_and_no_cross_hand(self):
        self.show(self.raw,self.state)
        self.assertEqual(self.view.positions[0].get(),"BTN*")
        self.assertFalse(self.view.hand_positions.positions)
        self.show(dict(self.raw,boundary=("desktop","T","next","flop")),self.state)
        self.assertNotIn("*",self.view.head.get())
        self.assertNotIn("*",self.view.positions[0].get())

    def test_raw_conflict_and_unbound_state_never_receive_caption(self):
        for key in self.state.locked219:
            self.raw["table"][key] = ui.value(None,"conflict")
        self.assertFalse(display_locks219(self.raw,self.state)["annotations219"])
        for change in (dict(evidence="other"),dict(status="expired"),dict(table_id="other"),
                       dict(hand_id="other"),dict(street="turn")):
            self.assertIs(display_locks219(self.raw,replace(self.state,**change)),self.raw)
