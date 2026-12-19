from pathlib import Path
from unittest import TestCase

import numpy as np

from poker_ai_pro.h5_831 import board_cards
from poker_ai_pro.observation import Field


def scene(index):
    frame = np.zeros((500,500,3),np.uint8)
    with np.load(Path(__file__).with_name("board246.npz"),allow_pickle=False) as data:
        frame[405:479,156:398] = data[str(index)]
    return frame


def read(frame):
    fields = {}
    board_cards(frame,"compact",Field,fields)
    return fields


class ColourEvidence246(TestCase):
    def test_visible_faces_and_unfinished_reveal(self):
        for index,cards in ((3225,("5s","8h","3c","4h","6c")),(3491,("9h","9s","2h"))):
            fields = read(scene(index))
            self.assertEqual(tuple(fields[f"board.{i}"].value for i in range(1,len(cards)+1)),cards)
            self.assertEqual(fields["board.verified246"].value,cards)
        partial = read(scene(3224))
        self.assertNotIn("board.verified246",partial)
        self.assertIsNone(partial.get("board.5",Field()).value)

    def test_inconsistent_suit_or_obscured_rank(self):
        frame = scene(3225)
        frame[442:469,354:389]=(30,40,200)
        self.assertNotIn("board.verified246",read(frame))
        frame = scene(3225)
        frame[414:439,353:373]=240
        self.assertNotIn("board.verified246",read(frame))

    def test_duplicate_and_stale_evidence(self):
        frame = scene(3491)
        fields = read(frame)
        frame[405:479,252:302] = frame[405:479,156:206]
        board_cards(frame,"compact",Field,fields)
        self.assertNotIn("board.verified246",fields)
        self.assertIsNone(fields["board.1"].value)
