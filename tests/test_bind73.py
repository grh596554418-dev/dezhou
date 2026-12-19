from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock
from poker_ai_pro.live_g54 import LiveG54,LivePrefix,opening_prefix
from poker_ai_pro.state import TableState
from poker_ai_pro.g54.p1_engine import DecisionEngine,bind_input,Rejected
from poker_ai_pro.g54.p1_rules import derive_limits
from poker_ai_pro.g54.state import TableState as Native
from poker_ai_pro.g54_offline_tree import evaluate

def fixture(unit=2,ante=6):
    bets=(0,)*7+(4,2)
    state=TableState(1,'ok',hand_id='fixture',street='preflop',dealer=1,
        hero_cards=('As','Ks'),visible_cards=(),pot=ante+6,
        seats=(True,)+(False,)*6+(True,True),contributions=bets,
        stacks=(998,)+(None,)*6+(994,996),hero_to_act=True)
    tracker=NS(balanced={'preflop':(bets,())},collected={'preflop':ante})
    with TemporaryDirectory() as tmp:
        return LiveG54(Path(tmp)/'unused.sqlite',f'{unit}/{2*unit}','standard').evaluate(
            state,tracker=tracker,route=(),positions={1:'BTN',8:'BB',9:'SB'},identities=(),
            source='a'*64,frame=0,log_path=Path(tmp)/'log',scope='fixture')

class Bind73(TestCase):
    def test_live_242(self):
        result=fixture()
        self.assertEqual(result['ledger_status'],'READY',str(result.get('failure_reason')))
        self.assertIsNone(result['selected_action'])
        q=evaluate(result,samples=16,baseline73=True)
        self.assertIn(('CALL',4),[(r['action'],r['target']) for r in q['actions']])
        snapshot=result['input_snapshot']
        state=Native(**snapshot['state'])
        replay=snapshot['replay']
        self.assertEqual(bind_input(state,replay).ledger.big_blind,4)
        lookup=Mock()
        with TemporaryDirectory() as tmp:
            DecisionEngine(Path(tmp)/'log',strategy_lookup=lookup,strategy_mode='VERIFIED').evaluate(
                state,replay=replay,limits=derive_limits)
        lookup.for_decision.assert_not_called()

    def test_reject_unverified(self):
        snap=fixture()['input_snapshot']
        state=Native(**snap['state'])
        replay=snap['replay']
        for change in [dict(ante=3),dict(blinds=[2,6]),dict(blinds=[2.,4]),dict(rules_status='UNKNOWN'),
                       dict(legal_rule_profile={}),dict(legal_rule_profile=dict(replay['legal_rule_profile'],clockwise_dealt_seats=[])),dict(legal_rule_profile=dict(replay['legal_rule_profile'],variant='NLHE_3_6_3_CUMULATIVE'))]:
            with self.assertRaises(Rejected):
                bind_input(state,dict(replay,**change))
        self.assertNotEqual(fixture(ante=9)['ledger_status'],'READY')
        self.assertNotEqual(fixture(unit=3)['ledger_status'],'READY')

    def test_prefix(self):
        row=dict(frame=1,street='preflop',collected=6,pot=12,contributions=(0,)*7+(4,2))
        self.assertEqual(opening_prefix(row,[9,8,1],9,8,2),[])
        self.assertIsNone(opening_prefix(row,[9,8,1],9,8))
        prefix=LivePrefix(2)
        prefix.capture(0,NS(fields={'surface':NS(value='lobby')}),NS(hand_id=None))
        self.assertEqual(prefix.unit,2)
