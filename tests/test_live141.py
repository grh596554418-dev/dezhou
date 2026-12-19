from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
from PIL import Image

from poker_ai_pro.history.store import transaction,ensure_player
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import audit141,panel
from poker_ai_pro.offline_review.identities import SeatIdentity
from tests.test_archive93 import sample


class Tracker:
    def apply(self,obs):
        _,state=sample(int(obs.frame_id.split(":")[-1])+1)
        return replace(state,table_id=obs.fields["table_id"].value,evidence=obs.frame_id)


def push(worker,i,fault=None):
    obs,_=sample(i+1,fault)
    fields=dict(obs.fields,surface=Field("table",1.))
    if worker.game=="standard":
        fields.pop("squid.seat.1")
    obs=replace(obs,fields=fields,source_id="desktop",frame_id=f"live:{i}")
    rows=tuple(SeatIdentity(status="known",name=f"Seat-{s}",player=s) for s in range(1,10))
    with Image.new("RGB",(20,30),(1,2,i)) as image:
        return worker.submit(i,image,obs,rows,stamp=obs.capture_ns,blocked=fault=="gap" and i==2)


class Fixture(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.history=self.root/"history.sqlite"
        with transaction(self.history) as db:
            for s in range(1,10):
                ensure_player(db,"wepoker",f"Seat-{s}")
        self.enterContext(patch.object(audit141,"StateTracker",Tracker))

    def start(self,name="a",game="classic-squid",**kw):
        directory=self.root/name
        directory.mkdir()
        worker=audit141.Audit(directory/"video.mp4",self.history,game,"3/6",**kw)
        self.addCleanup(worker.finish)
        return worker

    def play(self,worker,fault=None):
        for i in range(6):
            push(worker,i,fault)
        result=worker.finish()
        self.assertIsNone(result["error"])
        return result


class Live141(Fixture):
    def test_panel_gets_completed_worker_statistics(self):
        view=panel.Panel.__new__(panel.Panel)
        worker=view.audit141=self.start()
        row=self.play(worker)
        self.assertEqual((row["frames"],row["verified"]),(6,1))
        self.assertTrue(view.hand_audit_status()["closed"])
        self.assertTrue((worker.folder/"review-00000000.json").exists())

    def test_gap_and_bad_receipt_fail_closed(self):
        for case in ("gap","receipt","receipt_gap"):
            result=self.play(self.start(case),case)
            self.assertEqual(result["verified"],0)

    def test_order_overload_and_shutdown(self):
        worker=self.start(capacity=1)
        event=Event()
        try:
            with patch.object(worker,"_frame",side_effect=lambda *a:event.wait(3)):
                self.assertTrue(push(worker,0))
                self.assertFalse(push(worker,1))
                self.assertIn("队列满",worker.snapshot()["error"])
        finally:
            event.set()
        self.assertTrue(worker.finish()["closed"])
        self.assertFalse(push(worker,2))
        bad=self.start("bad")
        push(bad,1)
        self.assertIn("时间轴",bad.finish()["error"])
