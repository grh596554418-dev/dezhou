from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro import g54_offline_tree as tree
from poker_ai_pro.postprior70 import prior
from tests.spots55 import table


def response(cards, cost=900, pot=1020, board=('8s','8h','2d'), **changes):
    args=dict(position='CO', due=cost,call=cost,minimum=None,active=3,
              callers=0,raises=1,facing=(cost,pot-cost,2),total=pot,stack=1200,last=False,bb=6)
    return prior(board,cards,**dict(args,**changes))


class TestPostPrior(TestCase):
    def test_deep_jam_does_not_fold_most_trips(self):
        air,_=response(('3s','4h'))
        trips,_=response(('8c','Kd'))
        boat,_=response(('8c','2h'))
        self.assertLess(trips[0],.5)
        self.assertGreater(air[0],trips[0])
        self.assertLess(boat[0],trips[0])
        for d in (air,trips,boat):
            self.assertAlmostEqual(sum(d),1)
            self.assertEqual(d[2],0)

    def test_tiny_cost_and_previous_calls(self):
        hand=('5d','6d')
        tiny,_=response(hand,6,306)
        large,_=response(hand,150,450)
        improved,_=response(hand,150,450,total=600,callers=1)
        self.assertLess(tiny[0],.2)
        self.assertLess(tiny[0],large[0])
        self.assertLess(improved[0],large[0])

    def test_short_stack_and_legal_size(self):
        a,t=response(('Ac','8c'),24,300,minimum=48,stack=68)
        self.assertAlmostEqual(sum(a),1.)
        self.assertTrue(48<=t<=68)
        b,_=response(('Ac','8c'),500,300,stack=24,call=24)
        self.assertAlmostEqual(sum(b),1.)
        self.assertEqual(b[2],0)

    def test_no_future_cards_and_frozen_path(self):
        r=table(4,'flop')
        seen=[]
        def capture(board,hand,**args):
            seen.append((board,hand,args))
            return prior(board,hand,**args)
        with patch('poker_ai_pro.postprior70.prior',capture):
            tree.evaluate(r,samples=12,legacy_postflop=True)
            self.assertFalse(seen)
            tree.evaluate(r,samples=12)
        self.assertTrue(seen)
        s=r['input_snapshot']['state']
        for board,hand,ctx in seen:
            self.assertEqual(list(board),list(s['visible_cards']))
            self.assertFalse(set(hand)&set(s['hero_cards']))
            self.assertGreater(ctx['total'],0)
