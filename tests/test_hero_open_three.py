from unittest import TestCase

from poker_ai_pro.h5_831 import open_three, templates


class HeroOpenThreeTest(TestCase):
    def test_open_shape_can_corroborate_three_but_closed_eight_cannot(self):
        bank = templates()
        original = [(0.118, "3"), (0.160, "8")]
        expanded = [(0.118, "3"), (0.133, "8")]
        for key, mask in bank.items():
            if key.startswith("rank_3_"):
                with self.subTest(key=key):
                    self.assertEqual(open_three(mask, original, expanded), "3")
            elif key.startswith(("rank_8_", "hero_8_")):
                with self.subTest(key=key):
                    self.assertIsNone(open_three(mask, original, expanded))
        self.assertIsNone(open_three(next(mask for key, mask in bank.items()
                                           if key.startswith("rank_3_")),
                                     original, [(0.106, "8"), (0.118, "3")]))
