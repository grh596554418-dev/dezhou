from unittest import TestCase
from tests import test_readouts186 as f
from poker_ai_pro.offline_review.readouts import HandPositions
from poker_ai_pro.offline_review.button194 import display_positions

class Position(TestCase):
    def test_unbound_button_is_not_a_lineup(self):
        raw=f.frame(1)
        raw["boundary"]=("src","room",None,None)
        tracker=HandPositions(3)
        tracker.positions={1:"BTN",2:"SB"}
        self.assertEqual(display_positions(raw,tracker.positions,tracker),{1:"BTN"})
        raw["table"]["dealer"]["evidence"]="different"
        self.assertEqual(display_positions(raw,tracker.positions,tracker),{})
        self.assertEqual(len(tracker.positions),2)
    def test_contradictory_new_dealer_does_not_move_blinds_by_guess(self):
        raw=f.frame(2)
        tracker=HandPositions(3)
        self.assertEqual(display_positions(raw,{2:"BTN",5:"SB"},tracker),{1:"BTN"})

