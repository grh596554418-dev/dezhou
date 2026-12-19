import unittest
from unittest.mock import patch

import numpy as np

from poker_ai_pro.net160 import compact_net, _SAMPLES
from poker_ai_pro.replay_evidence import ACTION_CENTERS, winner_nets


def specimen(text, color=(30, 192, 222)):
    frame = np.zeros((984, 556, 3), dtype=np.uint8)
    x, y, _ = ACTION_CENTERS["compact"][3]
    for i, key in enumerate(text):
        h, w, bits = _SAMPLES[key][0]
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8))[:h*w].reshape(h, w)
        left = x-(11*(len(text)-1))//2+11*i-w//2
        frame[y-11-h:y-11, left:left+w][mask.astype(bool)] = color
    return frame, x, y


class CompactNetTest(unittest.TestCase):
    def test_digits(self):
        for number in (969, 147, 501, 375, 280):
            self.assertEqual(compact_net(*specimen("+"+str(number))), number)

    def test_negative_controls(self):
        self.assertIsNone(compact_net(*specimen("969")))
        self.assertIsNone(compact_net(*specimen("+097")))
        self.assertIsNone(compact_net(*specimen("+969", (225, 225, 225))))
        frame, x, y = specimen("+969")
        frame[y-15, x+32] = (30, 192, 222)
        self.assertIsNone(compact_net(frame, x, y))

    def test_disagreement(self):
        for values in ((969, 959, 969), (969, None, None)):
            with patch("poker_ai_pro.net160._read", side_effect=values):
                self.assertIsNone(compact_net(*specimen("+969")))

    def test_scope(self):
        frame, _, _ = specimen("+501")
        with patch("poker_ai_pro.net160.compact_net", side_effect=AssertionError):
            winner_nets(frame, "full")
        with patch("poker_ai_pro.replay_evidence.net_glyphs", return_value=[]):
            self.assertEqual(winner_nets(frame, "compact"), (None,)*3+(501,)+(None,)*5)



