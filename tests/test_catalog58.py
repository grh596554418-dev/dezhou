import unittest
from unittest.mock import patch
from poker_ai_pro import catalog58 as cat


class RiverCatalog(unittest.TestCase):
    def test_exact_and_transferred(self):
        contexts=list(cat.cases())
        self.assertEqual(len(contexts),690)
        for q,level in (contexts[0],contexts[-1]):
            result=cat.lookup(q)
            self.assertEqual(result['level'],level)
            self.assertEqual(result['target_bet'],q['bet'])
            self.assertFalse('call' in result)
            if level=='L2':
                self.assertLessEqual(result['loss_chips'],.31)
                self.assertNotEqual(result['source_bet'],q['bet'])

    def test_suit_and_range(self):
        q=next(c for c,l in cat.cases() if len({x[1] for x in c['board']})==4 and len({x[0] for x in c['board']})==5)
        hand,p=next(iter(cat.lookup(q)['policy'].items()))
        swap=str.maketrans('cdhs','dhsc')
        c=dict(q,board=[x.translate(swap) for x in q['board']],
               hero_cards=[hand[2:].translate(swap),hand[:2].translate(swap)])
        self.assertEqual(cat.lookup(c)['policy'],{hand.translate(swap):p})

    def test_reject(self):
        q=next(cat.cases())[0]
        for key,value in dict(bet=599,actor='IP',game='squid',active=3,tree='other',stack=601,
                              rake_model='floor',route='check',ranges='other',future=True,
                              hero_cards=q['board'][:2]).items():
            self.assertEqual(cat.lookup(dict(q,**{key:value}))['level'],'miss')
        with patch.object(cat,'EXPECTED','wrong'):
            self.assertEqual(cat.lookup(q)['level'],'miss')
