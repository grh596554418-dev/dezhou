import unittest

import cv2
import numpy as np

from poker_ai_pro.vision import MULTI_TURN_BUTTONS, TURN_BUTTONS, compact_turn


class CompactTurnTests(unittest.TestCase):
    def test_action_controls_and_conservative_unknown(self):
        frame = np.zeros((984, 556, 3), dtype=np.uint8)
        for point, color in zip(TURN_BUTTONS, ((50, 45, 230), (220, 120, 5), (220, 120, 5))):
            cv2.circle(frame, point, 29, color, -1)
        self.assertIs(compact_turn(frame)[0], True)

        cv2.circle(frame, TURN_BUTTONS[1], 30, (0, 0, 0), -1)
        self.assertIsNone(compact_turn(frame)[0])

        for point in TURN_BUTTONS[::2]:
            cv2.circle(frame, point, 30, (155, 155, 155), -1)
        self.assertIs(compact_turn(frame)[0], False)

    def test_multiplayer_check_buttons_do_not_persist(self):
        frame = np.zeros((984, 556, 3), dtype=np.uint8)
        colors = ((50, 45, 230), (220, 120, 5), (40, 130, 32))
        for position, color in zip(MULTI_TURN_BUTTONS, colors):
            cv2.circle(frame, position, 26, color, -1)
        self.assertIs(compact_turn(frame)[0], True)
        frame.fill(0)
        self.assertIsNone(compact_turn(frame)[0])

    def test_three_digit_call_uses_blue_button_outline(self):
        frame = np.zeros((984, 556, 3), dtype=np.uint8)
        left, middle, right = MULTI_TURN_BUTTONS
        cv2.circle(frame, left, 26, (50, 45, 230), -1)
        for point in (middle, right):
            cv2.circle(frame, point, 26, (220, 120, 5), -1)
        x, y = right
        cv2.rectangle(frame, (x-11, y-8), (x+11, y+6), (245, 245, 245), -1)
        self.assertIs(compact_turn(frame)[0], True)
        # The same central blue region without a circular rim is not a call button.
        frame[y-23:y+24, x-23:x+24] = 0
        cv2.rectangle(frame, (x-13, y-13), (x+13, y-1), (220, 120, 5), -1)
        self.assertIsNone(compact_turn(frame)[0])
