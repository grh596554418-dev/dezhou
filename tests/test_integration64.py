from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import json

from poker_ai_pro import multi55
from poker_ai_pro.retrieval58 import retrieve
from poker_ai_pro.review61 import CONTRACT
from tests.spots55 import table
from tests.test_general62 import royal


class Review64IntegrationTests(TestCase):
    def test_unchanged_two_batches(self):
        for squid in (False,True):
            r=royal(squid)
            base=retrieve(r,generalize=True,samples=400)
            with patch.object(multi55,'run',wraps=multi55.run) as traced:
                q=retrieve(r,generalize=True,review=True,samples=400)
                self.assertEqual(traced.call_count,2)
            v=q.pop('review')
            self.assertEqual(q,base)
            self.assertEqual(v['classification'],'clear_best',v)
            self.assertIsNone(v['recommendation'])
            self.assertFalse(v['formal'])
            self.assertEqual(v['seeds'],[58,1000061])
            self.assertEqual('maximin' in v,squid)
            if squid:
                self.assertEqual(v['maximin']['holdout_loss'],0)
                for row in v['maximin']['runs']:
                    self.assertAlmostEqual(min(a['loss'] for a in row['pure']),0)

    def test_final_only(self):
        r=royal(False)
        q=retrieve(r,generalize=True,review=True,samples=8,max_samples=500,epsilon=100)
        self.assertEqual(q['review']['classification'],'near_optimal')
        self.assertEqual(q['review']['samples'],[400,400])
        self.assertEqual(q['review']['seeds'][0],q['precision']['confirmation']['seed'])
        self.assertEqual(q['precision']['planned_draws'],816)

    def test_preflop_neutral_is_separate(self):
        r=table(9,'preflop')
        snap=r['input_snapshot']
        snap['replay']['game']='classic-squid'
        snap['state'].update(squid_remaining=8,squid_owners=['absent']*9)
        q=retrieve(r,generalize=True,review=True,samples=8,max_samples=8)
        self.assertEqual(q['precision']['planned_draws'],32)
        self.assertEqual(q['review']['classification'],'insufficient')
        self.assertEqual(len(q['review']['maximin']['runs']),2)
        self.assertNotIn('policy',q['generalization'])

    def test_scope(self):
        snap=Path(__file__).resolve().parents[1]/'poker_ai_pro_reports/fixture61.json'
        cases=[({},None),(json.loads(snap.read_bytes()),CONTRACT)]
        r=royal(True)
        r['input_snapshot']['state']['squid_remaining']=None
        cases.append((r,None))
        r=royal(False)
        r['input_snapshot']['replay']['rake_cap']=99
        cases.append((r,None))
        for r,c in cases:
            old=retrieve(r,samples=8,generalize=True,contract=c)
            q=retrieve(r,samples=8,generalize=True,review=True,contract=c)
            self.assertEqual(q.pop('review')['classification'],'unavailable')
            self.assertEqual(q,old)
        for eps in [-1,True,float('inf')]:
            with self.assertRaises(ValueError):
                retrieve(r,generalize=True,review=True,epsilon=eps)
