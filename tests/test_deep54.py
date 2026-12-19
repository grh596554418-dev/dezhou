import json
from importlib.util import find_spec
import unittest

import numpy as np

from poker_ai_pro.deep54 import solve
from poker_ai_pro.post_ref53 import cases


@unittest.skipUnless(find_spec('scipy'), 'Standalone sequence LP requires SciPy')
class Deep54(unittest.TestCase):
    def test_sequence_form(self):
        for s in cases():
            result=solve(s)
            json.dumps(result,allow_nan=False)
            x=np.asarray(result['hero_policy'])
            v=np.asarray(result['hero_action_ev_bb'])
            mass=np.array([sum(set(h).isdisjoint(o) for o in s['villain']) for h in s['hero']])
            np.testing.assert_allclose(x.sum(1),1.,atol=1e-7)
            self.assertLess(result['gap_bb'],1e-6)
            self.assertAlmostEqual(np.average((x*v).sum(1),weights=mass),result['value_bb'])
            self.assertAlmostEqual(np.average(v.max(1),weights=mass),result['value_bb'])
            if s['street']=='river':
                self.assertFalse(result['chance_cards'])
                self.assertEqual(result['future_upside_bb']+result['future_downside_bb'],0)
            for key,cards in result['chance_cards'].items():
                self.assertEqual(len(set(cards)),2)
                self.assertFalse(set(key.split())&set(cards))

    def test_known_river(self):
        s=dict(hero=[['As','Ah']],villain=[['Ks','Kh']],board='2c 3d 7d 8c 9s'.split(),
               pot_bb=12,bets_bb=[4,9,18],effective_bb=40)
        self.assertAlmostEqual(solve(s)['value_bb'],12)
        s['hero'],s['villain']=s['villain'],s['hero']
        self.assertAlmostEqual(solve(s)['value_bb'],0)
        s['villain']=s['hero']
        with self.assertRaises(ValueError):
            solve(s)

    def test_prefix_only(self):
        s=next(cases())
        self.assertEqual(solve(s),solve(dict(s,turn='Kd',river='6h',winner=2)))
