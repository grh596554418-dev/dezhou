"""Same-frame compact board evidence, including a real obstructed six."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro import h5_831 as h5
from poker_ai_pro.observation import Field


# Binary rank ink only, from compact replay frames on Dec 8 (355, 853,
# 1670). The last six is covered by an effect and resembles an eight.
SIX = """
...######...
.#########..
.##########.
#####..####.
####....###.
####........
####........
#########...
##########..
###########.
#####.#####.
####...####.
####...#####
####...#####
####...#####
####...#####
####...####.
####...####.
###########.
.##########.
..########..
....####....
"""

EIGHT = """
...#####....
.#########..
.##########.
#####.#####.
####...####.
####...####.
####...####.
####...####.
.#########..
..#######...
.#########..
#####.#####.
####...####.
####...####.
####...#####
####...#####
####...#####
####...####.
###########.
.##########.
.#########..
....###.....
"""

COVERED = """
...########...
...#######....
.#########.##.
##########.##.
#.########.#..
...########...
...########.#.
.#####..#####.
..###....###..
..##########..
..##########..
..###########.
..#####.#####.
..####...####.
..####...#####
..####...#####
..####...#####
..####...#####
..####...####.
..####...####.
..###########.
...##########.
....########..
......####....
"""


def face(glyph, ink=(24, 25, 223), suit=True):
    card = np.full((62, 41, 3), 249, dtype=np.uint8)
    mask = np.array([list(line) for line in glyph.split()]) == "#"
    height, width = mask.shape
    card[4:4+height, 5:5+width][mask] = ink
    if suit:
        card[39:54, 16:28] = ink
    return card


def board(*cards, geometry="compact"):
    canvas = np.full((984, 556, 3), (110, 143, 0), dtype=np.uint8)
    top = 410 if geometry == "compact" else 427
    for x, card in zip(h5.BOARD_X, cards):
        canvas[top:top+62, x+3:x+44] = card
    fields = {}
    h5.board_cards(canvas, geometry, Field, fields)
    return [fields.get(f"board.{i}", Field()).value for i in range(1, 6)]


class Board199(TestCase):
    def test_confirm_close_pairs_only_in_compact_geometry(self):
        cards = face(SIX), face(EIGHT, (221, 45, 24))
        with patch.object(h5, "_compact_loop_rank", return_value=None):
            self.assertEqual(board(*cards)[:2], [None, None])
        self.assertEqual(board(*cards), ["6h", "8d", False, False, False])
        self.assertEqual(board(*cards, geometry="full")[:2], [None, None])

    def test_missing_suit_occlusion_and_duplicate_are_not_repaired(self):
        self.assertIsNone(board(face(SIX, suit=False))[0])
        self.assertIsNone(board(face(COVERED))[0])
        self.assertEqual(board(face(SIX), face(SIX)), [None]*5)

    def test_alternate_font_must_independently_agree(self):
        rank = h5.card_rank_patch(face(SIX))
        scores = [(.11,"6"),(.14,"5")]
        self.assertEqual(h5._compact_loop_rank(rank, scores), "6")
        for pair in ([(.11,"6"),(.12,"5")], [(.11,"6"),(.14,"8")], [(.16,"6"),(.19,"5")]):
            self.assertIsNone(h5._compact_loop_rank(rank, pair))
        with patch.object(h5, "rank_distances", return_value=[(.05,"8"),(.12,"6")]):
            self.assertIsNone(h5._compact_loop_rank(rank, scores))

    def test_open_or_extra_holes_cannot_pass_on_scores_alone(self):
        six = h5.card_rank_patch(face(SIX))
        eight = h5.card_rank_patch(face(EIGHT))
        scores = [(.11,"6"),(.14,"5")]
        with patch.object(h5, "rank_distances", return_value=[(.05,"6"),(.12,"8")]):
            self.assertIsNone(h5._compact_loop_rank(eight, scores))
            six[14:16, :9] = 0
            self.assertIsNone(h5._compact_loop_rank(six, scores))
