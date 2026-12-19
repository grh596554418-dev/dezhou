import json
import unittest
from itertools import combinations

from poker_ai_pro.g54.poker_math.cards import reference_rank, DECK
from poker_ai_pro.post_texture53 import describe


class Texture53(unittest.TestCase):
    def test_nut_removal(self):
        r=describe(('Qh','8h','2h'),('Ah','3s'))
        self.assertTrue(r['texture']['monotone'])
        self.assertEqual(r['made'],'high_card')
        self.assertEqual(r['nut_rank'],(5,14,13,12,8,2))
        self.assertEqual(r['blockers']['nut_combos_removed'],1)
        self.assertEqual(r['blockers']['nut_combos_remaining'],0)
        self.assertEqual(len(r['draws']['flush']),9)
        self.assertEqual(len(r['next_cards']),47)
        json.dumps(r,allow_nan=False)

    def test_wheel_and_board_only(self):
        a=describe(('Ad','3s','2s'),('4s','Kd'))
        self.assertEqual(sorted(a['draws']['straight']),['5c','5d','5h','5s'])
        self.assertEqual(a['draws']['backdoor_flush_suits'],['s'])
        a=describe(('Ad','3s','2s','4d'),('Qc','Kd'))
        self.assertEqual(a['draws']['straight'],[])
        self.assertTrue(a['next_cards']['5h']['plays_board'])
        self.assertEqual(len(a['next_cards']),46)
        r=describe(('Ac','Kc','Qc','Jc','Tc'),('Th','Qh'))
        self.assertTrue(r['is_nuts'] and r['plays_board'])
        self.assertEqual(r['blockers']['tied_remaining'],990)
        self.assertEqual(r['next_cards'],{})

    def test_exhaustive_opponent_oracle(self):
        for board in (('7d','8d','3s'),('Kc','Ks','Kd','2s'),('2h','3h','6d','8s','9c')):
            hero=('6d','5d') if len(board)==3 else ('As','Ac')
            rank=reference_rank(board+hero)
            a=describe(board,hero)
            b=a['blockers']
            all_ranks=[(hole,reference_rank(board+hole)) for hole in
                       combinations([c for c in DECK if c not in board],2)]
            remaining=[r for hole,r in all_ranks if not set(hole)&set(hero)]
            self.assertEqual(rank,a['hero_rank'])
            self.assertEqual(a['nut_rank'],max(r for _,r in all_ranks))
            self.assertEqual(b['nut_combos_remaining'],remaining.count(a['nut_rank']))
            self.assertEqual(b['stronger_remaining'],sum(r>rank for r in remaining))
            self.assertEqual(sum(b['category_removed'].values()),len(all_ranks)-len(remaining))
            for card,row in a['next_cards'].items():
                self.assertEqual(row['rank'],reference_rank(board+hero+(card,)))

    def test_invalid(self):
        for board in (('2h','3h'),('As','3c','4c'),('3h','3h','4s')):
            with self.assertRaises(ValueError):
                describe(board,('As','Kc'))
