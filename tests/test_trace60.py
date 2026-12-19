"""Counter observations must survive the UI and logs without imputing missing values."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import cv2
import numpy as np

from poker_ai_pro.calibration import Calibration,H5_831
from poker_ai_pro.h5_831 import COUNTER
from poker_ai_pro.live_g54 import LiveG54
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.readouts import table_readings
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.state import StateTracker
from poker_ai_pro.vision import h5_squid_readings
from tests.test_poker_ai_pro_stage1 import observation


class Trace60(TestCase):
    def test_raw_counter_to_ledger_and_rendered_log(self):
        cal=Calibration.from_size(H5_831,834,1478,(0,0,834,1478))
        def make(value,confidence,box,reason):
            return Field(value,confidence,cal.roi(box),reason)
        frame=np.zeros((984,556,3),np.uint8)
        raw=(Path(__file__).parent/'fixtures/squid_seat5_absent.png').read_bytes()
        frame[66:94,69:99]=cv2.imdecode(np.frombuffer(raw,np.uint8),1)[:28,:30]
        obs=replace(observation(2),calibration_id=cal.id)
        h5_squid_readings(frame,make,obs.fields,'compact')
        badge_reason='covered_bottom_badge_same_hand_from:frame-1'
        obs.fields['squid.seat.1']=Field('present',.81,(447,1009,465,1027),badge_reason)
        tracker=StateTracker()
        tracker.apply(replace(observation(1),calibration_id=cal.id))
        state=tracker.apply(obs)
        self.assertEqual(state.squid_remaining,5)
        field=table_readings(obs,state)['table']['squid.remaining']
        self.assertEqual(field['value'],5)
        self.assertEqual(field['raw']['roi'],cal.roi(COUNTER))
        self.assertEqual(field['status'],'known')
        bets=(0,0,0,0,0,0,0,6,3)
        state=replace(state,hand_id='h',dealer=1,hero_to_act=True,pot=18,
            seats=(True,False,False,False,False,False,False,True,True),
            contributions=bets,stacks=(997,None,None,None,None,None,None,991,994))
        with TemporaryDirectory() as folder:
            log=Path(folder)/'panel.jsonl'
            runner=LiveG54(Path(folder)/'unused.sqlite','3/6','classic-squid')
            kwargs=dict(tracker=SimpleNamespace(balanced={'preflop':(bets,())},collected={'preflop':9}),
                route=(),positions={1:'BTN',8:'BB',9:'SB'},source='b'*64,frame=2,log_path=log,identities=())
            runner.evaluate(state,observation=obs,**kwargs)
            runner.evaluate(state,observation=observation(3),**kwargs)
            a,b=[json.loads(line)['input_snapshot'] for line in log.read_bytes().splitlines()]
            self.assertNotIn('squid_counter_evidence',b['replay'])
            ev=a['replay']['squid_counter_evidence']
            self.assertEqual(ev['raw']['roi'],list(cal.roi(COUNTER)))
            self.assertEqual(ev['accepted'],5)
            self.assertEqual(ev['hero_badge'],dict(value='present',confidence=.81,
                             roi=[447,1009,465,1027],reason=badge_reason))
            self.assertEqual(a['state']['squid_owners'][0],ev['hero_badge']['value'])
            self.assertEqual(a['state']['squid_remaining'],a['replay']['observed_squid']['remaining'])
            controller=TrainingAdvice()
            try:
                controller.key=('test',)
                controller.rendered=(dict(actions=[],profile_snapshot=None,history_responses={},
                                           ranges={},history_fallback='fixture'),a['replay'])
                shown=Path(folder)/'display.jsonl'
                controller.log_rendered(shown,4)
                row=json.loads(shown.read_bytes())
                self.assertEqual(row['squid_counter_evidence'],ev)
                self.assertEqual((row['decision_frame'],row['frame']),(2,4))
            finally:
                controller.close()

    def test_low_confidence_is_not_carried_or_inferred(self):
        tracker=StateTracker()
        tracker.apply(observation(1))
        for index,confidence,expected in [(2,.86,3),(3,.77,None),(4,0,None)]:
            obs=observation(index)
            obs.fields['squid.remaining']=Field(3 if confidence else None,confidence)
            for seat in range(1,10):
                obs.fields[f'squid.seat.{seat}']=Field('present' if seat<6 else 'absent',.9)
            self.assertEqual(tracker.apply(obs).squid_remaining,expected)
