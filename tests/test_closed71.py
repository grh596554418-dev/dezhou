from unittest import TestCase
from unittest.mock import patch
from accept64 import cases
from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.offline_review.unified69 import estimate
from poker_ai_pro.offline_review.training_capture import display
from tests.spots55 import table

class Closed(TestCase):
    def test_closed_and_split(self):
        for name,r in list(cases())[:2]:
            q=evaluate(r,refine=True)
            self.assertEqual(q['samples'],0)
            self.assertEqual(q['enumeration']['enumerated_combos'],990)
            self.assertEqual(q['enumeration']['outcomes']['win' if name=='win' else 'tie'],1)
            self.assertEqual([x['action'] for x in q['actions']],['FOLD','CALL'])
            self.assertEqual(q['actions'][1]['total_ev'],112 if name=='win' else 15)
            self.assertEqual(estimate(q,display)['method'],'range_enumeration')
            self.assertEqual(evaluate(r,refine=True,seed=99)['actions'],q['actions'])

    def test_conditional_mixed_range(self):
        _,r=next(cases())
        r['input_snapshot']['state'].update(hero_cards=['Ac','Ad'],visible_cards=['2c','4s','9d','Jh','7c'])
        def distribution(prior,*_):
            values={frozenset(('Jd','Jc')):3,frozenset(('Kh','Kd')):1}
            return {k:values.get(frozenset(k),0) for k in prior},{}
        with patch('poker_ai_pro.g54_offline_tree.adjusted_weights',distribution):
            q=evaluate(r,refine=True)
        self.assertEqual(q['enumeration']['outcomes'],dict(win=.25,tie=0.,loss=.75))
        self.assertEqual(q['actions'][1]['total_ev'],.25*112-.75*82)

    def test_open_river_uses_simulation(self):
        for n in (2,4):
            q=evaluate(table(n,'river'),refine=True)
            self.assertNotIn('enumeration',q)
            self.assertIn('paired71',q)
            self.assertEqual(q['paired71']['overlap'],estimate(q,display)['sampling_overlap'])
