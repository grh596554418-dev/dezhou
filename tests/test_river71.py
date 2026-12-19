from itertools import combinations
from unittest import TestCase
from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from poker_ai_pro.postprior70 import river_edge, prior, protected_call


ROYAL=('Ac','Kc','Qc','Jc','Tc')
FOUR=('Ah','As','Ad','Ac','Kd')


def response(board,hand,**kwargs):
    context=dict(position='CO',due=900,call=900,minimum=None,active=2,callers=0,
                 raises=1,facing=(900,100,1),total=1000,stack=1300,last=True,bb=6)
    return prior(board,hand,**dict(context,**kwargs))[0]


class River(TestCase):
    def test_blocker_and_exact_best_against_all_remaining(self):
        for board,hand in [
            (ROYAL,('4c','7s')), (FOUR,('7s','8s')),
            (('Ac','Kc','Qc','Jc','4s'),('Tc','7s')),
            (('Ac','Kc','Qc','Jc','4s'),('9c','7s')),
            (('7d','7s','7h','Ah','9h'),('7c','Ad')),
            (('9c','8d','7s','6c','5h'),('Ah','Kd'))]:
            best=max(mask_rank(board+h) for h in combinations(
                [c for c in DECK if c not in board+hand],2))
            actual=mask_rank(board+hand)
            self.assertEqual(river_edge(board,hand),(actual>best)-(actual<best))

    def test_unbeatable_and_exclusive(self):
        board=('Ac','Kc','Qc','Jc','4s')
        self.assertEqual(response(board,('Tc','7s'),active=9),(0.,1.,0.))
        self.assertGreater(response(board,('9c','7s'))[0],0.)
        self.assertGreater(response(board,('Tc','7s'),last=False)[0],0.)
        self.assertGreater(response(board,('Tc','7s'),minimum=1200)[2],0.)

    def test_split_and_short_price(self):
        for board in (ROYAL,FOUR):
            self.assertEqual(response(board,('4d','7s')),(0.,1.,0.))
            self.assertEqual(response(board,('4d','7s'),stack=40,call=40,total=200,active=4),(0.,1.,0.))
            self.assertFalse(protected_call(board,('4d','7s'),2,900,906,6))
            self.assertFalse(protected_call(board,('4d','7s'),4,900,1000,6))

    def test_live_board_not_misclassified_as_nuts(self):
        self.assertGreater(response(('9c','8d','7s','6c','5h'),('Ah','Kd'))[0],0.)
