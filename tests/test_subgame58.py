import unittest
from unittest.mock import patch
from poker_ai_pro.cases54 import cases
from poker_ai_pro.subgame58 import RULES,lookup,_index


class Restricted54(unittest.TestCase):
    def test_partition(self):
        seen=set()
        for r in cases():
            result=lookup(dict(r,**RULES))
            if r['split']=='dev':
                self.assertEqual(result['level'],'L1',result.get('reason'))
                self.assertEqual(result['reference']['id'],r['id'])
                seen.add(result['node_id'])
            else:
                self.assertEqual(result['level'],'miss')
        self.assertEqual(len(seen),108)

    def test_metadata_and_integrity(self):
        q=dict(next(cases()),**RULES)
        a=lookup(q)
        a['reference']['hero_policy'].clear()
        b=lookup(dict(q,id='different',split='unused'))
        self.assertEqual(a['node_id'],b['node_id'])
        self.assertEqual(len(b['reference']['hero_policy']),10)
        with patch('pathlib.Path.read_bytes',return_value=b'{}'):
            self.assertEqual(lookup(q)['level'],'miss')

    def test_no_implicit_rules(self):
        case=next(cases())
        self.assertEqual(lookup(case)['level'],'miss')
        q=dict(case,**RULES)
        for field,value in dict(street='river',board=[],squid=True,rake=0,tree='other',
                                hero=[],villain=[],position='CO',route='',pot_bb=9,
                                effective_bb=19,bets_bb=[],future=True).items():
            self.assertEqual(lookup(dict(q,**{field:value}))['level'],'miss')
