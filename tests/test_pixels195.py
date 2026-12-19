from unittest import TestCase
from tests import test_readouts186 as f
from copy import deepcopy

class Overlay(TestCase):
    def test_recover_display_only(self):
        tmp=f.Readouts186()
        tmp.setUp()
        v=tmp.v
        v.enable187(clock=lambda:100000001)
        data=f.frame(1)
        data["display195"]=(0,)*8+(12,)
        for row in data["seats"]:
            row["bet"]=dict(status="unknown",value=None,frame=data["frame"])
        for k in ("pot.total","pot.collected"):
            data["table"][k]["frame"]=data["frame"]
        before=deepcopy(data)
        f.display(v,data)
        self.assertEqual(data,before)
        self.assertEqual(v.values[1][1].get(),"12（核）")
        self.assertIsNone(v.stable.accepted[9,"bet"]["value"])
        v.hold187()
        self.assertEqual(v.values[1][1].get(),"—")
        data["display195"]=(0,)*8+(13,)
        f.display(v,data)
        self.assertEqual(v.values[1][1].get(),"—")


    def test_no_old_ledger_dependency_when_pixels_matched(self):
        from .test_independent192 import Independent192
        t=Independent192()
        t.setUp()
        v=t.frame(1,pot=522)
        v["display195"]=(0,0,0,309,48,48,0,48,0)
        for row in v["seats"]:
            row["bet"]["frame"]=v["frame"]
        v["seats"][3]["bet"].update(value=309,source="reconciled_stack_and_pot",evidence="old",status="known")
        for k in ("pot.total","pot.collected"):
            v["table"][k]["frame"]=v["frame"]
        t.show(v)
        self.assertEqual(t.seat(4)[1],"309（核）")
        self.assertEqual(t.seat(5)[1],"48（核）")
