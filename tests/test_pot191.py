from unittest import TestCase
from tests import test_readouts186 as f

class Total(TestCase):
    def test_direct_conflicting_total_is_labelled_and_never_copied_back(self):
        tmp=f.Readouts186()
        tmp.setUp()
        v=tmp.v
        v.enable187(clock=lambda:100000001)
        data=f.frame(1)
        data["money_conflict"]="seat"
        item=data["table"]["pot.total"]
        item.update(source="frame",frame=data["frame"],evidence=data["frame"],raw=dict(value=30,confidence=.79))
        f.display(v,data)
        self.assertEqual(v.header_cells[2].get(),"总底池 30?")
        self.assertEqual(item["source"],"frame")
        item["raw"]["confidence"]=.4
        f.display(v,data)
        self.assertEqual(v.header_cells[2].get(),"总底池 —")

