from unittest import TestCase
from poker_ai_pro.offline_review.readouts import HandPositions


class UndealtOverlayPositionsTest(TestCase):
    def test_zero_stack_buyin_seat_requires_ante_agreement_and_no_post(self):
        def read(ante, hidden, wager):
            return dict(boundary=("source",None,"one","preflop"),surface="table",
                        occupied=(True,)*9,not_dealt=hidden,
                        table={"dealer":dict(status="known",value=1),
                               "pot.collected":dict(status="known",value=ante)},
                        seats=[dict(seat=s,bet=dict(status="known",value={9:3,8:6,4:wager}.get(s,0)))
                               for s in range(1,10)])
        self.assertEqual(HandPositions(3).update(read(24,(),0)),{1:"BTN"})
        self.assertEqual(HandPositions(3).update(read(27,(4,),0)),{1:"BTN"})
        self.assertEqual(HandPositions(3).update(read(24,(4,),6)),{1:"BTN"})
        positions=HandPositions(3).update(read(24,(4,),0))
        self.assertEqual(len(positions),8)
        self.assertNotIn(4,positions)
        self.assertEqual((positions[9],positions[8]),("SB","BB"))
