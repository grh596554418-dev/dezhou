"""Only fully identical pixel regions qualify; no stale evidence or ledgers."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro import fast90 as fast, replay_evidence as evidence


class Regions201(TestCase):
    def setUp(self):
        def mock(module, name, **kwargs):
            return self.enterContext(patch.object(module, name, **kwargs))
        self.frame = np.full((*fast.REFERENCE_SIZE[::-1],3), (100,130,20),np.uint8)
        self.fast = fast.FastScan()
        self.layout = mock(fast.h5,"table_geometry",return_value="compact")
        self.terminal = mock(fast,"score_template",return_value=0.)
        self.room = mock(fast,"room_number",return_value=("123456",.95))
        mock(fast.RoomBoundary,"changed",return_value=False)
        self.action = mock(evidence,"_action_label",wraps=evidence._action_label)
        self.wager = mock(evidence,"_wager_candidates",wraps=evidence._wager_candidates)
        self.board = mock(fast,"_board_count",wraps=fast._board_count)
        self.money = mock(fast,"_money",wraps=fast._money)

    def read(self, i, **kwargs):
        return self.fast.read(None, i, frame=self.frame, **kwargs)

    def counts(self):
        return (self.action.call_count,self.wager.call_count,self.board.call_count)

    def test_exact_regions_and_current_capture_identity(self):
        self.read(1, seq=1)
        self.frame[0,0,2] ^= 1
        now = self.read(2, seq=2)
        self.assertEqual((now["capture_ns"], now["seq"]), (2,2))
        self.assertEqual(self.counts(),(9,9,1))
        self.assertEqual(self.money.call_count,2)
        x,y,z=fast.ACTION_CENTERS["compact"][3]
        self.frame[y,x+20,0] ^= 1
        self.frame[z-11,x-19,2] ^= 1
        x,y=fast.h5.COMPACT_WAGERS[2][:2]
        self.frame[y,x,1] ^= 1
        self.frame[405,fast.h5.BOARD_X[0]-2,0] ^= 1
        q=self.read(3,seq=3)
        self.assertEqual(self.counts(),(10,10,2))
        self.assertEqual(set(q["regions"]),{"seat.4.action","seat.3.bet","board.count"})
        # Even a return to the original crop has to be read again.
        self.frame[y,x,1] ^= 1
        self.read(4,seq=4)
        self.assertEqual(self.counts(),(10,11,2))

    def test_new_total_never_reuses_an_earlier_balance(self):
        self.wager.return_value=frozenset({0})
        with (patch.object(evidence,"white_number",side_effect=[27,27,27,25]),
              patch.object(fast.h5,"white_number",return_value=None),
              patch("poker_ai_pro.h5_stacks.plate_value",return_value=None)):
            self.assertEqual(self.read(1)["contributions"],(0,)*9)
            x,y=fast.h5.COMPACT_TOTAL[:2]
            self.frame[y,x,1]^=1
            changed=self.read(2)
        self.assertEqual(self.wager.call_count,9)
        self.assertIsNone(changed["contributions"])
        self.assertEqual(changed["status"],"missing")
        self.assertTrue(changed["clear"])

    def test_periodic_reads_bound_reuse_in_both_time_and_frames(self):
        for i in range(1,21):
            self.read(i)
        self.assertEqual(self.counts(),(9,9,1))
        self.read(21)
        self.assertEqual(self.counts(),(18,18,2))
        self.read(1_000_000_021)
        self.assertEqual(self.counts(),(27,27,3))

    def test_boundary_or_interruption_forces_all_regions(self):
        self.read(1,seq=1)
        self.assertEqual(self.read(2,seq=3)["reason"],"capture_gap")
        self.assertEqual(self.read(3,source="two")["reason"],"source_change")
        self.room.return_value=("654321",.93)
        self.assertEqual(self.read(4,source="two")["reason"],"room_change")
        self.layout.return_value="full"
        self.assertEqual(self.read(5,source="two")["reason"],"layout_change")
        self.terminal.return_value=1.
        self.assertEqual(self.read(6,source="two")["status"],"settlement")
        self.terminal.return_value=0.
        self.read(7,source="two")
        self.assertEqual(self.counts(),(54,54,6))

    def test_all_non_timing_results_match_full_scan(self):
        slow=fast.FastScan(reuse_regions=False)
        for i in range(1,8):
            if i in (2,5):
                x,y,right,bottom=fast.h5.COMPACT_WAGERS[4]
                self.frame[y:bottom,x:right,0] ^= 1
            original=slow.read(None,i,frame=self.frame,seq=i)
            current=self.read(i,seq=i)
            for report in (original,current):
                report.pop("elapsed_ms")
            self.assertEqual(current,original)
