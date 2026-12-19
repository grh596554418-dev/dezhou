from unittest import TestCase

from poker_ai_pro.offline_review.readouts import HandPositions


class VerifiedPositionsTest(TestCase):
    def test_only_unique_roster_and_compatible_posts_are_locked(self):
        tracker=HandPositions(3)
        def read(occupied, hand="one", wrong=False):
            return dict(boundary=("source",None,hand,"preflop"),surface="table",occupied=occupied,
                        table={"dealer":dict(status="known",value=1),
                               "pot.collected":dict(status="known",value=9)},
                        seats=[dict(seat=s,bet=dict(status="known",value={9:6,8:3}.get(s,0)
                                                    if wrong else {9:3,8:6}.get(s,0)))
                               for s in range(1,10)])
        occupied=[True,False,False,False,False,False,False,None,True]
        self.assertEqual(tracker.update(read(occupied,wrong=True)),{1:"BTN"})
        self.assertEqual(tracker.update(read(occupied)),{1:"BTN",9:"SB",8:"BB"})
        self.assertEqual(tracker.update(read([False]*9)),{1:"BTN",9:"SB",8:"BB"})
        self.assertEqual(tracker.update(read([True]+[None]*8,hand="two")),{1:"BTN",9:"SB",8:"BB"})
