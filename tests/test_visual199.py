"""Independently recognize the whole call amount and reject covered stacks."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from poker_ai_pro import vision, h5_831, h5_stacks, redplate140
from poker_ai_pro.observation import Field


def amount_crop():
    # Blue button digit mask. The '+' fringe adds one pixel to the leading digit.
    rows = (
        ".....................",
        ".......#.......####..",
        "......###....#######.",
        ".....####....##...###",
        ".....####...##+....##",
        "....##.##...##.....##",
        "...##..##..........##",
        "..##...##.........##.",
        "..##...##........##+.",
        ".##....##......###...",
        "+##########...###....",
        ".#########+..###.....",
        ".......##...+##......",
        ".......##...#########",
        ".......#....+########",
        ".....................",
    )
    top = np.full((16,43,3),100,np.uint8)
    values = {".":100, "+":165, "#":208}
    top[:,11:32,:] = np.array([[values[c] for c in row] for row in rows])[:,:,None]
    return top


class Visual199(TestCase):
    def test_wide_leading_digit_is_not_dropped(self):
        top = amount_crop()
        glyphs = h5_831.white_glyphs(top)
        self.assertEqual(len(glyphs),1)
        self.assertEqual(vision._call_digits199(top,glyphs),42)
        top[:,:22] = 100
        self.assertEqual(vision._call_digits199(top,h5_831.white_glyphs(top)),2)

    def test_disagreement_or_unexplained_pixels_withhold_amount(self):
        top = amount_crop()
        glyphs = h5_831.white_glyphs(top)
        with patch.object(h5_831,"white_number",side_effect=[42,42,42,47,42]):
            self.assertIsNone(vision._call_digits199(top,glyphs))
        top[0,6] = 220
        self.assertIsNone(vision._call_digits199(top,glyphs))

    def test_action_obscures_right_edge_and_conflicting_partial_reads(self):
        frame = np.zeros((984,556,3),np.uint8)
        x,y,r,b = h5_stacks.stack_boxes("compact")[6]
        fields = {"seat.7.stack":Field(162,.9), "seat.7.stack_candidate":Field(1,.82),
                  "seat.7.stack_supplement":Field(1,.82), "seat.7.occupied":Field(True,.9)}
        redplate140.invalidate(frame,fields)
        self.assertEqual(fields["seat.7.stack"].value,162)
        frame[y+1:y+17, x+38:r] = 210
        redplate140.invalidate(frame,fields)
        for key in ("stack","stack_candidate","stack_supplement"):
            evidence = fields["seat.7."+key]
            self.assertIsNone(evidence.value)
            self.assertEqual(evidence.reason,"stack_plate_edge_occlusion")
        self.assertTrue(fields["seat.7.occupied"].value)
