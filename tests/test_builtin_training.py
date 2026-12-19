import os
import tkinter as tk
from fractions import Fraction
from unittest import TestCase, skipUnless

from poker_ai_pro.offline_review import training


class TrainingTest(TestCase):
    def test_turn_net_ev(self):
        for index, expected in enumerate((Fraction(29), Fraction(-50,11))):
            _, values = training.calculate(index)
            self.assertEqual(values["fold"].net_ev, 0)
            self.assertEqual(values["call"].net_ev, expected)
            self.assertTrue(all(not value.unresolved for value in values.values()))

    @skipUnless(os.environ.get("POKER_TEST_TK") == "1", "requires a graphical Tk desktop")
    def test_choice_next_hand_and_expiry_clear_advice(self):
        root = tk.Tk()
        root.withdraw()
        view = training.Training(root)
        try:
            self.assertTrue(view.pending)
            self.assertIn("+29.00", view.details.cget("text"))
            view.buttons["call"].invoke()
            self.assertFalse(view.pending)
            self.assertNotIn("EV", view.details.cget("text"))
            view.next_hand()
            self.assertIn("-4.55", view.details.cget("text"))
            root.after_cancel(view.timer)
            view.expire()
            self.assertTrue(view.buttons["fold"].instate(["disabled"]))
            self.assertNotIn("EV", view.details.cget("text"))
        finally:
            view.close()
