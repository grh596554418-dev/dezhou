"""Independent offline regression cases for unseen legal decision prefixes."""
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import stress59
from poker_ai_pro.lookup59 import ASSET
from poker_ai_pro.retrieval58 import retrieve
from poker_ai_pro.review61 import CONTRACT
from tests.spots55 import _build, table


def royal(squid):
    # Facing an all-in for 39. With a royal flush the call wins for every runout.
    pre = [(i,None) for i in range(4,10)] if squid else []
    pre += [(1,18),(2,18)]
    if squid:
        pre.append((3,None))
    r = _build('royal62', 9 if squid else 2, 1, 'river',
               dict(preflop=pre, flop=[(2,0),(1,0)], turn=[(2,0),(1,0)], river=[(2,39)]),
               {2:60})
    snap = r['input_snapshot']
    snap['state'].update(hero_cards=['Ah','Kh'], visible_cards=['Jh','Th','Qh','4d','8c'])
    if squid:
        snap['state'].update(squid_owners=['absent']*9,squid_remaining=8)
        snap['replay'].update(game='classic-squid',squid_rules_status='UNVERIFIED')
    return r


class General62Tests(TestCase):
    def query(self, r, n=8, **kwargs):
        before = deepcopy(r)
        out = retrieve(r, generalize=True, samples=n, seed=802, **kwargs)
        self.assertEqual(before,r)
        self.assertIsNone(out['recommendation'])
        if 'generalization' in out:
            g = out['generalization']
            self.assertIs(g['formal'],False)
            self.assertIsNone(g.get('recommendation'))
            if g['status'] != 'stable':
                self.assertFalse(g.get('policy'))
        return out

    def test_unseen_terminal_values(self):
        for squid in [False,True]:
            with self.subTest(squid=squid):
                r = royal(squid)
                out = self.query(r,400)
                self.assertEqual(out['level'],'L3')
                self.assertIsNone(out['match'])
                self.assertNotIn(out['fingerprint'],json.loads(ASSET.read_bytes()))
                g = out['generalization']
                self.assertEqual(g['status'],'stable',g)
                probs = {(x['action'],x['target']):x['probability'] for x in g['policy']}
                self.assertAlmostEqual(probs['CALL',39],1.)
                self.assertAlmostEqual(sum(probs.values()),1.)
                call = next(x for x in out['math']['actions'] if x['action']=='CALL')
                # 120 gross less 3 rake less 39 incremental. Nine-handed adds 27 dead chips.
                self.assertAlmostEqual(call['chip_ev'],104 if squid else 78)

    def test_fresh_preflop_seed_and_sampling_floor(self):
        r = table(9,'preflop')
        s = r['input_snapshot']
        s['replay']['game']='classic-squid'
        s['state'].update(hero_cards=['9d','5s'],squid_remaining=5,
                          squid_owners=['present']*3+['absent']*6)
        g = self.query(r)['generalization']
        self.assertEqual(g['status'],'unstable',g)
        self.assertNotEqual(g['seed'],g['validation_seed'])
        self.assertEqual(g,self.query(r)['generalization'])
        self.assertEqual(self.query(table(4,'turn'))['generalization']['status'],'unstable')

    def test_disagreeing_validation_sample(self):
        original = stress59.solve
        def changed(*args,**kwargs):
            row = original(*args,**kwargs)
            if kwargs['seed'] != 802:
                row['matrix'] = [[-x for x in line] for line in row['matrix']]
            return row
        with patch.object(stress59,'solve',changed):
            g = self.query(royal(True),400)['generalization']
        self.assertEqual(g['status'],'unstable')
        self.assertGreater(g['holdout_loss'],1.5)

    def test_conflicts_and_absent_data(self):
        for squid in [True,False]:
            r = royal(squid)
            r['input_snapshot']['replay']['rake_cap']=19
            self.assertEqual(self.query(r)['generalization']['status'],'unsupported')
        r = royal(True)
        r['input_snapshot']['state']['squid_remaining']=None
        out = self.query(r)
        self.assertEqual(out['level'],'L4')
        self.assertNotIn('generalization',out)
        self.assertNotIn('generalization',self.query({}))

    def test_contract_priority_and_opt_in(self):
        fixture = Path(__file__).resolve().parents[1]/'poker_ai_pro_reports/fixture61.json'
        r = json.loads(fixture.read_bytes())
        old = retrieve(r,contract=CONTRACT,samples=8,seed=802)
        self.assertEqual(old['level'],'L1')
        self.assertEqual(old,self.query(r,contract=CONTRACT))
        self.assertNotIn('generalization',retrieve(royal(True),samples=8))
        invalid = self.query(royal(True),contract={'model':'squid61'})
        self.assertEqual(invalid['generalization']['status'],'unsupported')
