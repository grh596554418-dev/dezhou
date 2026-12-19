import unittest
import numpy as np
from poker_ai_pro.g54_preflop_approx import audited_snapshot
from poker_ai_pro.pf_tree52 import play
from tests.pf_spots import spot, spots


class Tree52(unittest.TestCase):
    def test_cumulative_reopening(self):
        for amount in (33,34):
            # 4 opened to 20. Two subsequent short increases sum to 13 or 14.
            b,_ = audited_snapshot(spot('short',4,1,[(4,20)],overrides={1:29,2:amount+3}))
            r = play(b,('ALL_IN',26),[[.97,.99,.80,.99]],(0,0,0))
            self.assertEqual(r['raises'][0],amount-32)
            self.assertEqual(r['wagers'][0,3]>amount,amount==34)
            self.assertEqual(r['realization'][0],1.)

    def test_repeated_aggression_and_shove(self):
        b,_ = audited_snapshot(dict(spots())['unopened_9'])
        r = play(b,('RAISE',18),np.full((1,9),.99),(0,)*8)
        self.assertEqual(r['raises'][0],4)
        self.assertTrue(np.all(r['wagers']==2397))
        self.assertEqual(r['realization'][0],1.)
        with self.assertRaises(ValueError):
            play(b,('CHECK',0),[[.6]*9],(0,)*8)

    def test_position_spr_and_checks(self):
        def fraction(button,depth):
            b,_=audited_snapshot(spot('hu',2,1 if button else 2,
                                       [] if button else [(1,6)],depth))
            r=play(b,('CALL' if button else 'CHECK',6),[[.50,.5]],(0,))
            self.assertEqual(r['wagers'].tolist(),[[6,6]])
            return r['realization'][0]
        self.assertLess(fraction(False,100),fraction(True,100))
        self.assertLess(fraction(False,100),fraction(False,20))

    def test_batch_equivalence_styles_and_caps(self):
        rng = np.random.default_rng(109)
        for record in spots():
            b,menu=audited_snapshot(record[1])
            order=b.provenance['legal_rule_profile']['clockwise_dealt_seats']
            seats=[b.hero_seat]+[s for s in order if s!=b.hero_seat and s in b.snapshot.active]
            caps=[dict(b.snapshot.remaining)[s]+b.snapshot.street_contributions[s-1] for s in seats]
            m=len(seats)
            scores=rng.random((48,m))
            policy=rng.integers(2,size=(48,m-1))
            for item in menu:
                move=item['action_type'],item['min_amount']
                result=play(b,move,scores,policy)
                live,wagers=result['active'],result['wagers']
                self.assertTrue(np.all(live.any(axis=1)))
                self.assertTrue(np.all(wagers<=caps))
                self.assertTrue(np.all(~live|(wagers==caps)|(wagers==wagers.max(axis=1,keepdims=True))))
                alt=play(b,move,scores,policy^(~result['sensitive']))
                for key in result:
                    np.testing.assert_array_equal(result[key],alt[key])
