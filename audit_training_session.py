"""Full recording audit using the normal panel advance path."""
from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

import cv2
from PIL import Image

root = Path(__file__).resolve().parent
version = sys.argv[1]
if version == "v27":
    previous = root / "poker_ai_pro_reports" / "v28_baseline_runtime"
    with ZipFile(root / "panel_backups/Poker_AI_Pro_Live_v27.zip") as archive:
        archive.extractall(previous)
    sys.path.insert(0, str(previous))
from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
from poker_ai_pro.offline_review import panel as module
from poker_ai_pro.g54_offline_tree import evaluate
import tkinter as tk

session = root / "live_recordings/20261208_012240_577d5758"
video = session / "video.mp4"
times = [json.loads(line)[0] for line in (session/"frames.jsonl").open(encoding="utf8")]
out = root/"poker_ai_pro_reports"/f"v28_full_{version}"
out.mkdir(exist_ok=False)
sha = sha256(video.read_bytes()).hexdigest()

def frames(_):
    capture=cv2.VideoCapture(str(video))
    try:
        for index, stamp in enumerate(times):
            ok,image=capture.read()
            if not ok:
                raise ValueError(f"Missing video frame {index}")
            yield index,time.perf_counter_ns(),Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),"desktop","recording"
        assert not capture.read()[0]
    finally:
        capture.release()

flags=Namespace(ldplayer=True,desktop=None,live_engine="g54",blinds="3/6",game="classic-squid",
                demo=False,layout=H5_831,templates=None,tesseract=None,content_rect=(0,0,*H5_ENCODED_SIZE),
                replay_cues=True,identity_db=root/"poker_ai_pro_history.sqlite",live_log=out/"panel.jsonl",g54_bundle=None)
window=tk.Tk()
window.withdraw()
with patch.object(module,"source_frames",frames):
    panel=module.Panel(window,flags,None,None)
    panel.identities.start_playback()
    panel.vision.nickname_ocr=False
    original=panel.g54.evaluate
    result=None
    def intercept(*args,**kwargs):
        global result
        result=original(*args,**kwargs)
        return result
    panel.g54.evaluate=intercept
    try:
        with (out/"frames.jsonl").open("w",encoding="utf8",buffering=1) as log:
            active_key=None
            evaluated=None
            for index in range(len(times)):
                result=None
                if not panel.advance():
                    raise ValueError(f"Panel stopped at {index}")
                obs,state,actual,_=panel.review_input or (None,None,index,None)
                assert actual==index
                status=panel.latest.get("status",{}) if panel.latest else {}
                hero=bool(state and state.hero_to_act is True)
                key=(state.hand_id,state.street) if hero else None
                if key!=active_key:
                    evaluated=None
                    active_key=key
                row=dict(frame=index,video_s=index/2,capture_ns=times[index],source_sha256=sha,
                         hand=state.hand_id if state else None,street=state.street if state else None,
                         surface=status.get("surface"),hero=hero,pot=state.pot if state else None)
                if result:
                    row.update({k:result.get(k) for k in ("ledger_status","decision_status","failure_reason")})
                    if row["ledger_status"]=="READY" and evaluated is None:
                        try:
                            audit=evaluate(result,samples=400)
                            evaluated=index
                            row["ev"]=audit["actions"]
                        except (KeyError,ValueError,RuntimeError) as error:
                            row["ev_error"]=str(error)
                log.write(json.dumps(row,ensure_ascii=False)+"\n")
    finally:
        panel.close()
