from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from poker_ai_pro import batch115
from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.history.store import transaction
from poker_ai_pro.offline_review import archive82, continuous176, review182, live_recording
from tests import test_recording82 as f


def group():
    return dict(start=0,end=5,parts=[dict(start=0,end=5,terminal=[],reasons=["capture93_capture_gap"])],
                terminal_seen=False,status="pending",number=1)


class Review182(TestCase):
    def test_uncertain_or_expensive_windows_declined(self):
        clocks=[(i,i,"mss",(0,0,834,1478)) for i in range(12)]
        times=list(range(0,12,2))
        def test(c,limit=12):
            return review182.windows([group()],times,c,limit)
        self.assertEqual(test(clocks),([[0,10]],[]))
        self.assertEqual(test(clocks,8)[1][0]["reason"],"budget")
        for change in ((3,4,"mss",clocks[0][3]),(3,3,"dxcam",clocks[0][3]),(3,3,"mss",(5,0,834,1478))):
            self.assertEqual(test(clocks[:3]+[change]+clocks[4:])[1][0]["reason"],"source_break")

    def test_real_dense_auxiliary_cannot_write_primary(self):
        root=Path(self.enterContext(TemporaryDirectory()))
        hist=root/"history.sqlite"
        with transaction(hist):
            pass
        primary=live_recording.LiveRecording(root)
        aux=continuous176.Continuous(primary.video,capacity=12)
        try:
            with Image.new("RGB",H5_ENCODED_SIZE,"#234561") as image:
                for i in range(12):
                    ns=1_000_000_000+100_000_000*i
                    aux.offer(image,dict(capture_ns=ns,region=(0,0,*H5_ENCODED_SIZE),backend="mss"))
                    if i%2==0:
                        primary.capture(image,ns,f.SEATS)
        finally:
            primary.close()
            aux.close()
        video=primary.video
        state=json.loads(archive82.state_path(video).read_bytes())
        ids=root/"groups.json"
        index=dict(path=str(ids))
        batch115.publish(ids,dict(hands=[group()],video_sha256=state["video_sha256"],
                                   frames_sha256=state["frames_sha256"]))
        before=hist.read_bytes()
        with patch.object(review182,"ReplayVision") as reader,patch.object(review182,"StateTracker") as tracker:
            reader.return_value.read.side_effect=f.observe
            tracker.return_value.apply.side_effect=f.track
            result=review182.run(video,state,hist,index,workers=1)
        self.assertEqual(result["status"],"completed",result)
        report=batch115.read(result["path"])
        self.assertEqual(report["windows"],[[0,10]])
        self.assertEqual(report["mapping"],[[2*i,i] for i in range(6)])
        self.assertEqual(report["scanned"],len(report["landmarks"])+11)
        self.assertTrue((video.parent/report["scratch"]).is_file())
        self.assertEqual(before,hist.read_bytes())
        with video.with_name(continuous176.INDEX).open("ab") as log:
            log.write(b"corrupt")
        self.assertEqual(review182.run(video,state,hist,index,workers=1)["status"],"failed")
        self.assertEqual(before,hist.read_bytes())

    def test_independent_recheck_ignores_finished_cache(self):
        case=f.Recording82("test_unconfirmed_receipt_stays_pending")
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.record()
        self.assertEqual(case.process()["inserted"],1)
        before=[p.read_bytes() for p in (case.status,case.history,case.video)]
        output=case.root/"isolated"
        result=review182.recheck(case.video,output,case.history,workers=1)
        self.assertNotIn("reused",result)
        self.assertTrue(batch115.read(output/"recheck182.json")["isolated"])
        self.assertEqual(before,[p.read_bytes() for p in (case.status,case.history,case.video)])
        with self.assertRaises(ValueError):
            review182.recheck(case.video,output,case.history)
        with self.assertRaises(ValueError):
            review182.recheck(case.video,case.video.parent/"child",case.history)

    def test_delayed_net_conflict_and_new_hand(self):
        g=group()
        g["parts"][0].update(terminal=[5,6],dealer=7)
        _,tail=next(review182._tails([g],[i*500000000 for i in range(20)],
                                    [g,dict(start=12)]))
        self.assertEqual(tail,list(range(5,12)))
        rows={i:dict(dealer=7,hero=[],banner=True,status="ok",board=[False]*5,
                     net=[41 if i>=9 else None]+[None]*8) for i in tail}
        result=lambda:review182._receipt(g,tail,rows)
        self.assertEqual(result()["frames"],[9,10,11])
        self.assertEqual(result()["status"],"repeated")
        rows[11]["net"][0]=14
        self.assertEqual(result()["status"],"conflict")
        self.assertIsNone(result()["net"])
        rows[10]["dealer"]=8
        self.assertEqual(result()["status"],"single")
        rows[8]["banner"]=False
        self.assertEqual(result()["status"],"unread")
