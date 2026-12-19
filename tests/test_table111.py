from dataclasses import FrozenInstanceError, asdict, replace
from unittest import TestCase
from poker_ai_pro.table111 import deal, STREETS


class TestTable(TestCase):
    def test_replay_rotation_and_forced_money(self):
        for bb in (4,6):
            for i,button in enumerate((1,9,8,7,6,5,4,3,2,1)):
                d=deal(11,i,bb=bb)
                self.assertEqual(d,deal(11,i,bb=bb))
                self.assertEqual(d.button,button)
                self.assertEqual(d.positions[button-1],"BTN")
                self.assertEqual(sum(d.forced),6*bb)
                self.assertEqual(d.forced[d.sb_seat-1],bb)
                self.assertEqual(d.forced[d.bb_seat-1],bb+bb//2)
                self.assertEqual(len(set(sum(d.holes,())+d.board)),23)
            self.assertEqual((deal(1).sb_seat,deal(1).bb_seat),(9,8))
            self.assertNotEqual(deal(11).board,deal(11,9).board)

    def test_actor_isolation_and_prefix(self):
        d=deal(3)
        for seat in range(1,10):
            for street,n in zip(STREETS,(0,3,4,5)):
                v=d.view(seat,street)
                self.assertEqual(v.board,d.board[:n])
                self.assertEqual(v.hand,d.holes[seat-1])
                self.assertFalse({"seed","holes","deal"} & asdict(v).keys())
                with self.assertRaises(FrozenInstanceError):
                    v.seat=0
        with self.assertRaises(FrozenInstanceError):
            d.bb=4

    def test_rejects_invalid_replay(self):
        for kwargs in [dict(bb=5),dict(button=True),dict(hand=-1)]:
            with self.assertRaises(ValueError):
                deal(0,**kwargs)
        d=deal(0)
        with self.assertRaises(ValueError):
            replace(d,board=d.holes[2]+d.board[2:])
        with self.assertRaises(ValueError):
            d.view(0,"river")
