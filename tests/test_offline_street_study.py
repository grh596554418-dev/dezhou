import unittest
from offline_street_study import play,flop,runouts
class CrossStreet(unittest.TestCase):
 def test_isolation(self):
    def trace(t,r):return play(3,flop+[t,r],12)['actions']
    self.assertEqual(trace('2c','Ad')[:2],trace('2c','8d')[:2])
    self.assertEqual(trace('2c','Ad')[0],trace('Ad','2c')[0])
    self.assertNotEqual(trace('2c','Ad')[1],trace('Ad','2c')[1])
    with self.assertRaises(ValueError):play(3,flop+['As','2c'],2)
 def test_short(self):
    r=play(9,flop+['2c','8d'],12)
    self.assertEqual([a[2] for a in r['actions'][0]['actions'][:3]],[12,24,36])
    self.assertEqual(r['actions'][0]['actions'][-1],(2,'CALL',30))
    self.assertEqual(r['dead'],54)
    self.assertEqual(r['gross'],243)
    self.assertEqual(r['layers'][-1]['eligible'],(1,3))
    self.assertAlmostEqual(sum(r['net'])+r['rake'],81)
 def test_refund(self):
    r=play(3,runouts(3,True)[0],180,pre=True)
    self.assertEqual(r['refund'],144)
    self.assertEqual(r['gross'],84)
    self.assertEqual(r['dead'],6)
    self.assertAlmostEqual(sum(r['net'])+r['rake'],18)
