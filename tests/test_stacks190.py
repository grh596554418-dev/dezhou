from unittest import TestCase
from tests import test_readouts186 as f


class Stacks(TestCase):
    def test_amount_conflict_does_not_hide_independent_stacks(self):
        tmp=f.Readouts186()
        tmp.setUp()
        v=tmp.v
        v.enable187(clock=lambda:100000001)
        raw=f.frame(1)
        raw["money_conflict"]="pot"
        raw["seats"][0]["stack"]["value"]=-1
        f.display(v,raw)
        self.assertEqual(v.values[0][2].get(),"—")
        self.assertEqual(v.values[1][2].get(),"88")
        self.assertEqual(v.values[1][1].get(),"—")
        self.assertFalse(v.advice.get())

