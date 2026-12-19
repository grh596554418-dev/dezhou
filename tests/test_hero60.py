import unittest
from poker_ai_pro.hero60 import HeroEvidence,KEY,ROOM,COVERED,mark
from poker_ai_pro.observation import Field, Observation
import numpy as np


class HeroBadge(unittest.TestCase):
    def setUp(self):
        self.history=HeroEvidence()

    def step(self,t,value=None,hand='a',table='t',source='s',texture='00ee00ff'):
        field=Field(value,.86,reason='visible_bottom_avatar_badge') if value else Field(reason=COVERED)
        o=Observation(str(t),source,t*1_000_000_000,'c',{KEY:field,ROOM:Field(texture)})
        self.history.update(o,table,hand)
        return o.fields[KEY]

    def test_cover(self):
        self.assertIsNone(self.step(0).value)
        for t,value in enumerate(['present','absent']):
            self.step(2*t+1,value)
            result=self.step(2*t+2)
            self.assertEqual(value,result.value)
            self.assertTrue(result.reason.endswith(':'+str(2*t+1)))

    def test_boundaries(self):
        for changes in [dict(hand='new'),dict(hand=None),dict(table='other'),dict(source='other')]:
            self.step(0,'present')
            self.assertIsNone(self.step(1,**changes).value)
        self.step(0,'present')
        self.assertIsNone(self.step(2).value)
        self.step(0,'present',table=None)
        self.assertEqual(self.step(1,table=None).value,'present')
        self.assertIsNone(self.step(2,table=None,texture='ff00ff00').value)

    def test_no_refresh_from_cover(self):
        self.step(0,'present')
        for i in range(1,13):
            self.assertEqual(self.step(i).value,'present')
        self.assertIsNone(self.step(13).value)

    def test_blue_overlay_never_absent(self):
        frame=np.zeros((984,556,3),np.uint8)
        frame[690:722,260:296]=(255,170,0)
        fields={KEY:Field('absent',.86)}
        mark(frame,fields,'compact',Field)
        self.assertEqual(fields[KEY].reason,COVERED)
        self.assertIsNone(fields[KEY].value)
