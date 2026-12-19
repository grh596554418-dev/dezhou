from unittest import TestCase
from poker_ai_pro.offline_review.baseline188 import windows, CASES


class Anchors(TestCase):
    def test_reject_wrong_frame_and_spurious_zero(self):
        rows = [None]*6100
        for i in [*range(5715,5866), *range(6056,6097), *CASES]:
            total, base = CASES.get(i,(4207,729))
            pot = dict(total=total,collected=base,visible_wagers=[None]*9)
            data = dict(integrity87=dict(pot=pot),capture_ns=i*100000000,
                        capture84=dict(fast90=dict(board_count=3)))
            rows[i] = dict(frame=i,recorded_frame=i,hand=None,street=None,latency80=data)
        self.assertEqual(windows(rows), [('street',151,15.0), ('wager',41,4.0)])
        rows[6056]['latency80']['integrity87']['pot']['visible_wagers'][0] = 0
        with self.assertRaises(ValueError):
            windows(rows)
        rows[5255]['frame'] += 1
        with self.assertRaises(ValueError):
            windows(rows)

