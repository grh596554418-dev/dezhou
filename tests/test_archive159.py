"""Exercise spawn, ring reuse and a failed block without a desktop or user history."""
import os
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

from poker_ai_pro.calibration import H5_831,H5_ENCODED_SIZE
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.vision import normalized
from poker_ai_pro.offline_review import archive159 as archive,live_recording
from tests import test_recording82 as fixtures


def stamp(i):
    return 99+i*239000000+i*i


def frame(i):
    image=Image.new("RGB",H5_ENCODED_SIZE,(35,145,117) if i%5==0 else (60+i,12,20))
    if i%5==0:
        ImageDraw.Draw(image).rectangle((347,374,495,402),fill="black")
    image.putpixel((0,0),(i,20,30))
    return image


def stream(n):
    return ((i,i*500_000_000,frame(i),"example","video_offset") for i in range(n))


def evidence(n):
    return ((stamp(i),[i]) for i in range(n))


class Archive159(TestCase):
    def test_all_fields_full_sequence_spawn_and_ring_wrap(self):
        original=cv2.getNumThreads(),os.environ.get("OMP_THREAD_LIMIT")
        reader=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=True)
        stats={}
        observed=[]
        count=15
        for i,image,names,obs,canonical in archive.observations(
                stream(count),evidence(count),reader,"录像.mp4",count,2,stats,with_canvas=True):
            self.assertEqual(i,len(observed))
            self.assertEqual(names,[i])
            self.assertEqual(image.getpixel((0,0)),(i,20,30))
            self.assertTrue(np.array_equal(canonical,normalized(image)))
            self.assertEqual(obs,reader.read(image,f"live:{i}","录像.mp4",stamp(i)))
            observed.append(obs)
        self.assertEqual(len(observed),count)
        self.assertEqual(observed[0].status,"ok")
        self.assertGreater(len(observed[0].fields),50)
        self.assertEqual((stats["parallel"],stats["serial"],stats["fallback"]),(count,0,None))
        self.assertEqual(stats["max_inflight"],12)
        self.assertEqual((cv2.getNumThreads(),os.environ.get("OMP_THREAD_LIMIT")),original)

    def test_worker_limits_and_short_clips(self):
        with patch.dict(os.environ,{"POKER_ARCHIVE_WORKERS":""}),patch.object(os,"cpu_count",return_value=16):
            self.assertEqual(archive.count(79),1)
            self.assertEqual(archive.count(80),8)
            self.assertEqual(archive.count(999,1),1)
            self.assertEqual(archive.count(999,10),10)
            for value in (True,0,-1,11):
                with self.assertRaises(ValueError):
                    archive.count(128,value)
        with patch.dict(os.environ,{"POKER_ARCHIVE_WORKERS":"3"}):
            self.assertEqual(archive.count(128),3)
        with patch.object(archive.sys,"frozen",True,create=True):
            self.assertEqual(archive.count(128,8),1)

    def test_fault_after_first_block_retries_uncommitted_frames_only(self):
        stats={}
        called=[]
        def serial(img,key,source,ts):
            called.append(key)
            return fixtures.observe(img,key,source,ts)
        class Pool:
            closed=False
            def submit(self,fn,block,source):
                def result():
                    if block[0][1]:
                        raise RuntimeError("simulated OCR error")
                    return [fixtures.observe(None,f"live:{i}",source,t) for slot,i,t in block],0,0
                return SimpleNamespace(result=result)
            def shutdown(self,**kw):
                self.closed=True
        pool=Pool()
        reader=SimpleNamespace(read=serial)
        with patch.object(archive,"_open",return_value=(pool,{})):
            rows=[(i,obs.capture_ns) for i,img,names,obs in
                  archive.observations(stream(17),evidence(17),reader,"x",17,2,stats)]
        self.assertTrue(pool.closed)
        self.assertEqual(rows,[(i,stamp(i)) for i in range(17)])
        self.assertEqual(called,[f"live:{i}" for i in range(4,17)])
        self.assertEqual((stats["parallel"],stats["serial"],stats["fallback"]),(4,13,"RuntimeError"))

    def test_archive_serial_fallback_imports_once(self):
        case=fixtures.Recording82()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.record()
        with (patch.object(archive,"_open",side_effect=OSError("cannot allocate worker")),
              patch.object(live_recording,"ReplayVision") as vision,
              patch.object(live_recording,"StateTracker") as tracker):
            vision.return_value.read.side_effect=fixtures.observe
            tracker.return_value.apply.side_effect=fixtures.track
            result=live_recording.archive_recording(case.video,case.archive,case.history,case.pending,workers=2)
        self.assertEqual((result["inserted"],case.hands()),(1,1))
        self.assertEqual(vision.return_value.read.call_count,12)

    def test_bad_clock_and_invalid_offsets_still_rejected(self):
        reader=SimpleNamespace(read=lambda img,key,source,t:fixtures.observe(img,key,source,t+1))
        with self.assertRaisesRegex(ValueError,"Observation and recorded frame"):
            list(archive.observations(stream(1),evidence(1),reader,"x",1,1,{}))
        with self.assertRaisesRegex(ValueError,"Decoded frame"):
            list(archive.observations([(0,1,frame(0),"x",None)],evidence(1),reader,"x",1,1,{}))
