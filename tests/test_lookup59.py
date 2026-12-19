import json
from unittest import TestCase
from unittest.mock import patch
from tests.spots55 import table
from poker_ai_pro import lookup59
from poker_ai_pro.retrieval58 import retrieve,_hash,_validated

class SquidLookup59(TestCase):
    def setUp(self):
        self.r=table(9,'river')
        snap=self.r['input_snapshot']
        snap['replay']['game']='classic-squid'
        snap['state'].update(squid_owners=['absent']*2+['present']*7,squid_remaining=1)
        self.key=_validated(self.r)[3]
        self.row=dict(street='river',active=9,profiles=3,seed=1,validation_seed=2,
            eligible=True,holdout_loss=0,weighted_error=0,errors=[0],left=1,origin='synthetic',
            samples=1000,moves=[['CHECK',0]],matrix=[[1,1,1]],scope='sample',columns='stress',
            cert=dict(primal=[1],dual=[0,1,0],lower=1,upper=1,gap=0))
    def check_result(self):
        with patch.object(lookup59,'_read',return_value={_hash(self.key):self.row}):
            return retrieve(self.r,contract={'model':'squid59'},samples=8)
    def test_full_and_missing(self):
        self.assertEqual(self.check_result()['level'],'L1')
        self.assertEqual(retrieve(self.r,samples=8)['level'],'L3')
        s=self.r['input_snapshot']['state']
        s['squid_remaining']=None
        t=self.check_result()
        self.assertEqual(t['level'],'L4')
        self.assertIsNone(t['match'])
        self.assertIsNone(s['squid_remaining'])
        self.assertEqual(t['counterfactual'],dict(inferred=True,remaining=1,case_found=True,eligible=True))
        s['squid_remaining']=2
        self.assertNotIn('counterfactual',self.check_result())
    def test_refusal(self):
        for data in [dict(moves=[['BET',1]]),dict(eligible=False),dict(holdout_loss=2),
                     dict(weighted_error=2),dict(cert=dict(self.row['cert'],lower=2))]:
            with patch.dict(self.row,data):
                self.assertEqual(self.check_result()['level'],'L3')
        with patch.object(lookup59,'EXPECTED','wrong'):
            self.assertEqual(retrieve(self.r,contract={'model':'squid59'},samples=8)['level'],'L3')
        self.r['input_snapshot']['replay']['observed_squid']={'remaining':3}
        self.assertEqual(self.check_result()['match_reason'],'conflicting_observation')

    def test_rules(self):
        replay=self.r['input_snapshot']['replay']
        replay.update(squid_payment_rule=dict(lookup59.PAYMENT,status='USER_CONFIRMED'),
                      squid_rules_status='UNVERIFIED')
        self.assertEqual(self.check_result()['match_reason'],'unverified_squid_rules')
        with patch.dict(self.r['input_snapshot']['state'],squid_remaining=None):
            self.assertTrue(self.check_result()['counterfactual']['inferred'])
        replay['squid_rules_status']='VERIFIED'
        self.assertEqual(self.check_result()['level'],'L1')
        for name,value in [('timing','each_hand'),('unit','chip'),('amount_per_recipient',5),
                           ('payer','winner'),('recipients','all')]:
            with patch.dict(replay['squid_payment_rule'],{name:value}):
                self.assertEqual(self.check_result()['match_reason'],'conflicting_squid_payment')
        with patch.dict(replay['legal_rule_profile'],short_open_rule='other'):
            self.assertEqual(self.check_result()['level'],'L4')
