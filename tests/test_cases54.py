import hashlib
import json
import unittest
from collections import Counter

from poker_ai_pro.cases54 import cases
from poker_ai_pro.g54.poker_math.cards import validate_cards
from poker_ai_pro.post_ref53 import cases as legacy


class FrozenInputs(unittest.TestCase):
    def test_split_and_fingerprint(self):
        rows=list(cases())
        encoded=json.dumps(rows,sort_keys=True).encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         '4d62c24d882594bc718154c887ff05fd1973e09a6c14ca883535741b72b7a350')
        self.assertEqual(len({x['id'] for x in rows}),144)
        def key(x):
            return tuple(sorted(c[0] for c in x['board'][:3]))
        self.assertEqual(len(set(map(key,rows))),144)
        self.assertFalse(set(map(key,legacy())) & set(map(key,rows)))
        for street,count in [('flop',3),('turn',4),('river',5)]:
            sub=[s for s in rows if s['street']==street]
            self.assertEqual(Counter(s['split'] for s in sub),dict(dev=36,holdout=12))
            self.assertTrue(all(len(s['board'])==count for s in sub))
            for split in ('dev','holdout'):
                group=[s for s in sub if s['split']==split]
                self.assertEqual({s['effective_bb']/s['pot_bb'] for s in group},{2,4,8})
                self.assertEqual(len({s['route'] for s in group}),4)
                self.assertEqual({s['position'] for s in group},{'BTN','CO','HJ'})

    def test_game_validity(self):
        for s in cases():
            bets=s['bets_bb']
            self.assertEqual(len(set(bets)),3)
            self.assertTrue(0<bets[0]<bets[1]<bets[2]<=s['effective_bb'])
            self.assertGreater(bets[-1],s['pot_bb'])
            for side,other in [('hero','villain'),('villain','hero')]:
                self.assertEqual(len({frozenset(h) for h in s[side]}),10)
                for h in s[side]:
                    self.assertEqual(len(h),2)
                    validate_cards((*h,*s['board']))
                    self.assertTrue(any(not set(h)&set(v) for v in s[other]))
            self.assertTrue(any(set(h)&set(v) for h in s['hero'] for v in s['villain']))
