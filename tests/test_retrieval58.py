import json
import unittest
from poker_ai_pro.retrieval58 import retrieve
from tests.spots55 import _build,table,spots


def snapshot(context):
    from poker_ai_pro.catalog58 import lookup
    opening=(context['pot']-6)//2
    lines=dict(preflop=[(1,opening),(2,opening)],flop=[(2,0),(1,0)],turn=[(2,0),(1,0)])
    start=context['stack']+opening+3
    r=_build('restricted',2,2,'river',lines,{1:start,2:start})
    cards=next(iter(lookup(context)['policy']))
    r['input_snapshot']['state'].update(visible_cards=list(context['board']),hero_cards=[cards[:2],cards[2:]])
    return r


class Retrieval(unittest.TestCase):
    def test_fallback(self):
        for r in [table(2,'river'),table(9,'preflop'),dict(spots())['classic_squid']]:
            out=retrieve(r,samples=8)
            self.assertEqual(out['level'],'L3')
            self.assertIsNone(out['recommendation'])
            json.dumps(out,allow_nan=False)
        r['input_snapshot']['state']['squid_remaining']=None
        out=retrieve(r,samples=8)
        self.assertEqual((out['level'],out['math_level']),('L4','L3'))
        self.assertIsNone(out['math']['actions'][0]['combined_ev'])
        r['input_snapshot']['state']['pot']+=1
        self.assertIsNone(retrieve(r,samples=8)['math'])

    def test_bound_subgames(self):
        from poker_ai_pro.catalog58 import cases
        for label in ('L1','L2'):
            q=next(c for c,l in cases() if l==label)
            r=snapshot(q)
            a=retrieve(r,contract=q)
            self.assertEqual(a['level'],label,a.get('match_reason'))
            r['input_snapshot']['replay'].update(frame=2000,source_sha256='1'*64,river='As')
            self.assertEqual(a,retrieve(r,contract=q))
            self.assertEqual(retrieve(r,samples=4)['level'],'L3')
            for change in [dict(stack=500),dict(ranges='unknown'),dict(bet=999)]:
                self.assertEqual(retrieve(r,contract=dict(q,**change),samples=4)['level'],'L3')
            r['input_snapshot']['state']['hero_cards']=['As','As']
            self.assertEqual(retrieve(r,contract=q)['level'],'L4')

    def test_rules_and_query_key(self):
        from poker_ai_pro.catalog58 import cases
        from poker_ai_pro.retrieval58 import subgame
        q,_=next(iter(cases()))
        r=snapshot(q)
        a=retrieve(r,contract=q)
        other=retrieve(r,contract=dict(q,bet=999),samples=4)
        self.assertEqual(a['fingerprint'],other['fingerprint'])
        self.assertNotEqual(a['query_fingerprint'],other['query_fingerprint'])
        for k,v in [('rake_percent',2),('rake_rate_bps',100),('rake_model','floor'),('rake_cap',6)]:
            r['input_snapshot']['replay'][k]=v
            rejected=retrieve(r,contract=q,samples=4)
            self.assertEqual(rejected['match_reason'],'conflicting_rules')
            self.assertNotEqual(a['fingerprint'],rejected['fingerprint'])
            del r['input_snapshot']['replay'][k]
        self.assertEqual(subgame('river9',q)['level'],'L1')
        self.assertEqual(subgame('river9',dict(q,bet=999))['level'],'L4')
        self.assertEqual(subgame('unknown',q)['level'],'L4')
