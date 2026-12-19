"""Clock joins, bounded work, source discontinuities and resumable evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from poker_ai_pro import batch115
from poker_ai_pro.calibration import H5_ENCODED_SIZE
from poker_ai_pro.history.store import transaction
from poker_ai_pro.offline_review import (
    archive82, continuous176, live_recording, review182, reviewqueue261 as queue)
from tests import test_recording82 as f


def group(n,a,b,button=4):
    part=dict(start=a,end=b,dealer=button,reasons=[],terminal=[])
    return dict(number=n,start=a,end=b,parts=[part],terminal_seen=False,status="pending")


def expand(spans):
    return [i for a,b in spans for i in range(a,b+1)]


class ReviewQueue261(TestCase):
    def setUp(self):
        self.clocks=[(i*100_000_000,i,"mss",(0,0,831,1477)) for i in range(400)]
        self.times=[self.clocks[i][0] for i in range(0,400,2)]
        self.groups=[group(1,2,16),group(2,98,115),group(3,116,119)]

    def test_long_and_adjacent_cuts_precede_whole_windows(self):
        # 16.4 seconds between endpoints, 163 interior C frames. Two C
        # context frames per side, independent of encoded FPS.
        p=queue.plan(self.groups,self.times,self.clocks,172)
        self.assertEqual([x["selected"] for x in p["bridges"]],[163,1])
        self.assertEqual(p["bridges"][0]["context"],[31,197])
        got=expand(p["windows"])
        self.assertEqual(len(got),len(set(got)))
        self.assertEqual(len(got),172)
        self.assertEqual(p["deferred"][0]["reason"],"budget")
        full=queue.plan(self.groups,self.times,self.clocks,500)
        all_reads=got+expand(p["remaining"])
        self.assertEqual(sorted(all_reads),expand(full["windows"]))
        self.assertTrue(all(i in got for i in range(31,198)))

    def test_multiple_gaps_dedup_and_noncoincident_clocks(self):
        # Three fragments of one hand; the middle fragment is a single frame.
        g=group(1,0,45)
        g["parts"]=[group(1,a,b)["parts"][0] for a,b in [(0,10),(15,15),(22,45)]]
        p=queue.plan([g],[t+1 for t in self.times],self.clocks,26)
        self.assertEqual([(x["first"],x["last"]) for x in p["bridges"]],
                         [(21,30),(31,44)])
        self.assertTrue(all(x["selected"]==x["frames"] for x in p["bridges"]))
        self.assertEqual(expand(p["windows"]),list(range(19,45)))

    def test_auxiliary_break_disallows_bridge(self):
        for pos in (1,2,3):
            clocks=self.clocks[:]
            row=list(clocks[50])
            row[pos]={1:52,2:"dxcam",3:(10,10,831,1477)}[pos]
            clocks[50]=tuple(row)
            p=queue.plan(self.groups,self.times,clocks,400)
            self.assertEqual(p["bridges"][0]["reason"],"source_break")
            self.assertFalse(any(a<50<b for a,b in p["windows"]))
        self.groups[1]["parts"][0]["boundary"]="room_changed"
        self.groups[2]["parts"][0]["dealer"]=8
        self.assertEqual(queue.plan(self.groups,self.times,self.clocks,400)["bridges"],[])

    def test_context_never_crosses_source_break_at_padding(self):
        self.clocks[31]=(self.clocks[31][0],31,"dxcam",(0,0,831,1477))
        p=queue.plan(self.groups,self.times,self.clocks,400)
        self.assertEqual(p["bridges"][0]["context"],[32,197])
        self.assertFalse(any(a<=31 and b>=32 for a,b in p["windows"]))

    def test_real_video_page_retry_interrupt_and_corrupt_page(self):
        root=Path(self.enterContext(TemporaryDirectory()))
        history=root/"history.sqlite"
        with transaction(history):
            pass
        before=history.read_bytes()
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
        ids=video.with_name("groups.json")
        batch115.publish(ids,dict(hands=[group(1,0,1),group(2,3,5)],
            video_sha256=state["video_sha256"],frames_sha256=state["frames_sha256"]))
        # Keep the initial page small to exercise resumability on a real clip.
        plan=queue.plan
        reader=self.enterContext(patch.object(review182,"ReplayVision"))
        reader.return_value.read.side_effect=f.observe
        tracker=self.enterContext(patch.object(review182,"StateTracker"))
        tracker.return_value.apply.side_effect=f.track
        with patch.object(queue,"plan",lambda gs,ts,cs,b:plan(gs,ts,cs,7)):
            result=review182.run(video,state,history,dict(path=str(ids)),workers=1)
        self.assertEqual(result["status"],"completed",result)
        report=result["path"]
        data=batch115.read(report)
        self.assertEqual(result["queued"],4)
        self.assertEqual(len(data["auxiliary_rows"]),7)
        first=review182.resume(video,report,budget=1)
        self.assertEqual(first["remaining"],3)
        with patch.object(review182,"_decode",side_effect=ValueError("interrupted")):
            with self.assertRaisesRegex(ValueError,"interrupted"):
                review182.resume(video,report,budget=3)
        second=review182.resume(video,report,budget=3)
        self.assertEqual(second["remaining"],0)
        self.assertEqual(review182.resume(video,report)["scanned"],0)
        rows=list(data["auxiliary_rows"])
        for page in (first,second):
            rows.extend(batch115.read(page["path"])["rows"])
        self.assertEqual(sorted(row["frame"] for row in rows),list(range(11)))
        Path(first["path"]).write_bytes(b"{}")
        with self.assertRaises(ValueError):
            review182.resume(video,report)
        self.assertEqual(history.read_bytes(),before)
