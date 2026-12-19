import unittest
from poker_ai_pro.foundation import derive_limits,layer_pots
from poker_ai_pro.post_baseline53 import prefix
from poker_ai_pro.g54_preflop_approx import audited_snapshot
from tests.spots55 import spots


class Snapshots55(unittest.TestCase):
    def test_legal(self):
        data=dict(spots())
        self.assertEqual(len(data),37)
        for name,row in data.items():
            with self.subTest(name=name):
                s=row['input_snapshot']['state']
                if s['street']=='preflop':
                    b,choices=audited_snapshot(row)
                else:
                    b,_,choices=prefix(row)
                self.assertTrue(choices)
                p=derive_limits(b,continuation=True)
                self.assertEqual(p['active'],{'river_sidepots':{1,2,4,5},'to_heads_up':{1,2}}.get(
                    name,set(range(1,sum(s['seats'])+1))))
                self.assertEqual(b.snapshot.pot,s['pot'])

    def test_pots(self):
        b,p,choices=prefix(dict(spots())['river_sidepots'])
        self.assertIn(('CALL',60),choices)
        self.assertEqual({i for i,v in p['remaining'].items() if v==0},{4,5})
        w=b.ledger.balances('blind','wager')
        w[1]+=60
        pots=layer_pots(b.ledger.balances('ante'),w,p['active'],merge=True)
        self.assertEqual([(t.gross,t.eligible) for t in pots],
                         [(93,(1,2,4,5)),(90,(1,2,5)),(168,(1,2))])
