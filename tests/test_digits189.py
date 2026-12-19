from unittest import TestCase
from tests.test_readouts186 import frame,display
from copy import deepcopy


class Partial(TestCase):
    def test_two_fresh_frames_and_no_carry(self):
        import tests.test_readouts186 as fixture
        f=fixture.Readouts186()
        f.setUp()
        v=f.v
        v.enable187(clock=lambda:now)
        for i in (1,2,3,4):
            data=frame(i)
            now=data["capture_ns"]
            for k in ("pot.total","pot.collected"):
                data["table"][k]["frame"]=data["frame"]
            data["seats"][8]["bet"]=dict(value=None,status="conflict",frame=data["frame"],
                raw=dict(reason="seat_amount_unreconciled"),
                candidate=dict(value=12 if i < 3 else 75,confidence=.79,reason="unreconciled_visible_digits"))
            before=deepcopy(data)
            display(v,data)
            self.assertEqual(v.values[1][1].get(),"12?" if i==2 else "—")
            self.assertEqual(before,data)
            self.assertIsNone(v.stable.accepted[9,"bet"]["value"])

