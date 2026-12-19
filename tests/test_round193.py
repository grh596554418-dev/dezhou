from unittest import TestCase
from tests import test_readouts186 as f

class Marks(TestCase):
    def test_counter_transition_does_not_keep_missing_old_round_badge(self):
        tmp=f.Readouts186()
        tmp.setUp()
        v=tmp.v
        v.enable187(clock=lambda:now)
        for i in (1,2,3):
            data=f.frame(i)
            now=data["capture_ns"]
            if i>1:
                data["table"]["squid.remaining"]["value"]=8
                data["seats"][8]["squid"]=f.value(None,"unknown")
            f.display(v,data)
        self.assertEqual(v.header_cells[3].get(),"剩余鱿鱼 8")
        self.assertEqual(v.values[1][3].get(),"—")
        self.assertEqual(v.values[0][3].get(),"无")

