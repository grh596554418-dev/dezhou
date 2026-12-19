import json
from unittest import TestCase
from copy import deepcopy
from poker_ai_pro.history.recovery66 import recover
from poker_ai_pro.history.approved66 import _approved,ASSET,EXPECTED

def example(note=''):
    # SB raises after the field acts. A caller with 6 already in supplies evidence.
    actions=[(6,'blind',3),(7,'blind',6),(1,'call',6),(2,'fold',None),
             (3,'fold',None),(4,'fold',None),(5,'fold',None),(6,'raise',36),
             (7,'fold',None),(1,'call',30)]
    roster=[]; events=[]
    raw=dict(hand=dict(small_blind=3,big_blind=6,squid_game=1,hand_id='test',notes=note),
             hand_players=[],players=[],actions=[])
    for n in range(1,8):
        roster.append(dict(hand_id=1,ordinal=n,dealt=None,player_id=n,seat=None,position=None,observed_name=str(n)))
        raw['hand_players'].append(dict(hand_id='test',position=None,player_id=n))
        raw['players'].append(dict(player_id=n,display_name=str(n)))
    for i,(n,k,v) in enumerate(actions,1):
        a=dict(record_order=i,action=k,original_action=k,hand_id='test',street='preflop',is_inferred=0,
               player_id=n,raw_name=str(n),amount=v)
        raw['actions'].append(a)
        events.append(dict(seq=i,kind=k,roster_ordinal=n,street='preflop',hand_id=1,provenance='imported',
            amount=None,amount_semantics=None,raw_amount=json.dumps(v),raw_json=json.dumps(a)))
    h=dict(raw_json=json.dumps(raw),external_key='test',review_status='verified',button_seat=None,id=1,sb=3,bb=6,mode='classic_squid')
    return h,roster,events

class RecoveryTests(TestCase):
    def test_actual_manifest(self):
        self.assertEqual(len(_approved(ASSET.read_bytes(),EXPECTED)),111)
    def test_proven(self):
        args=example()
        before=deepcopy(args)
        r,e,proof=recover(*args)
        self.assertEqual(args,before)
        self.assertTrue(all(x['seat'] is None and x['dealt']==1 for x in r))
        self.assertEqual([x['position'] for x in r],['UTG','LJ','HJ','CO','BTN','SB','BB'])
        self.assertEqual(e[-1]['amount'],30)
        self.assertEqual(proof['preflop_gross'],99)
    def test_no_assumed_fill(self):
        h,r,e=example()
        with self.assertRaises(ValueError):recover(h,r,e[:-1])
        raw=json.loads(h['raw_json'])
        raw['actions'][-1].update(action='fold',original_action='fold',amount=None)
        e[-1].update(kind='fold',raw_amount='null',raw_json=json.dumps(raw['actions'][-1]))
        h['raw_json']=json.dumps(raw)
        with self.assertRaisesRegex(ValueError,'ambiguous_raise'):recover(h,r,e)
        raw['hand']['notes']='加到36'
        h['raw_json']=json.dumps(raw)
        self.assertEqual(recover(h,r,e)[1][7]['amount'],36)
    def test_contradiction(self):
        h,r,e=example()
        r[1]['position']='BB'
        raw=json.loads(h['raw_json'])
        raw['hand_players'][1]['position']='BB'
        h['raw_json']=json.dumps(raw)
        with self.assertRaisesRegex(ValueError,'position_conflict'):recover(h,r,e)
