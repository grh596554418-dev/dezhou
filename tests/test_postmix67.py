"""Postflop evidence boundaries and end-to-end training tree checks."""
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from tests.spots55 import table
from poker_ai_pro.history.postmix67 import mixes
from poker_ai_pro.history.raise_responses import shrunk_response
from poker_ai_pro.g54_offline_tree import evaluate


def seats(n=12, street='flop'):
    return [dict(seq=i,hand_id=i,position='BB',active=3,prior_call=False,size='<=half',
                 depth='<=100bb',player_id=41 if i<n else 42,action='fold' if i<n else 'call',
                 street=street,raise_number='first') for i in range(n+24)]


def read(rows, **kwargs):
    args=dict(street='flop',active=3,position='BB',prior=False,size='<=half',
              depth='<=100bb',player=41,kind='first')
    return mixes(rows,**{**args,**kwargs})


def run(rows,seat=None,street='flop'):
    r=table(3,street)
    if seat:
        r['input_snapshot']['replay']['reviewed_player_ids']={'3':seat}
    fixture=SimpleNamespace(scan=lambda *args,**kwargs:rows)
    with patch.dict('sys.modules',{'poker_ai_pro.history.postscan67':fixture}), \
         patch('poker_ai_pro.g54_offline_tree.history_by_id',return_value={}):
        return evaluate(r,history_db='fixture',samples=256,seed=67)


class PostMixTests(TestCase):
    def test_no_cross_and_held(self):
        pool=seats()
        for args in ({'street':'river'},{'active':2},{'kind':'reraise'}):
            self.assertEqual(read(pool,**args)[0][0],0)
        self.assertEqual(read([dict(r,source_label='video_20261204_1849') for r in pool])[0][0],0)
        self.assertEqual(read(pool[:11]*4)[0][0],0)
        self.assertEqual(read([dict(r,hand_id=r['hand_id']%4) for r in pool])[0][0],0)

    def test_cap_and_no_double_count(self):
        for street in ('flop','turn','river'):
            g,p,log=read(seats(12,street),street=street)
            self.assertEqual(log['group_hands'],24)
            self.assertEqual(log['personal_hands'],12)
            self.assertEqual(g,(.25,0,.25,0))
            self.assertEqual(p,(.25,.25,0,0))
            final=shrunk_response(shrunk_response((0.,0.,1.),g),p)
            self.assertEqual(final,(.25,.1875,.5625))
            self.assertEqual(log['prior_weight'],final[2])
        self.assertEqual(read(seats(11))[1][0],0)
        self.assertEqual(read(seats()[:20])[1][0],0)
        self.assertEqual(read(seats(),player=None)[1][0],0)
        self.assertEqual(read(seats(),size='>pot')[1][0],0)

    def test_evidence_changes_ev(self):
        base=run([])
        generic=run(seats())
        specific=run(seats(),41)
        self.assertEqual(run(seats(street='turn'))['actions'],base['actions'])
        self.assertEqual(run(seats()[:11])['actions'],base['actions'])
        def ev(q):return [x['total_ev'] for x in q['actions']]
        self.assertNotEqual(ev(base),ev(generic))
        self.assertNotEqual(ev(generic),ev(specific))
        self.assertIsNone(specific['recommendation'])
        self.assertTrue(any(x['personal_weight'] and x['simulated_uses']
                            for x in specific['history_responses'].values()))
        jam=lambda q:next(x for x in q['actions'] if x['action']=='ALL_IN')
        self.assertEqual(jam(base),jam(specific))
