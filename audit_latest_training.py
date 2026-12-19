"""Full recording audit using the normal panel advance path."""
from argparse import Namespace
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

import cv2
from PIL import Image

root = Path(__file__).resolve().parent
version = sys.argv[1]
if version in {"v27","v34"}:
    previous = root / "poker_ai_pro_reports" / f"{version}_baseline_runtime"
    with ZipFile(root / f"panel_backups/Poker_AI_Pro_Live_{version}.zip") as archive:
        archive.extractall(previous)
    sys.path.insert(0, str(previous))
from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
from poker_ai_pro.offline_review import panel as module
from poker_ai_pro.observation import Field,Observation
from poker_ai_pro.g54_offline_tree import evaluate
import tkinter as tk

session = root / (sys.argv[2] if len(sys.argv)>2 else "live_recordings/20261208_012240_577d5758")
video = session / "video.mp4"
times = [json.loads(line)[0] for line in (session/"frames.jsonl").open(encoding="utf8")]
out = root/"poker_ai_pro_reports"/f"{session.name}_full_{version}"
out.mkdir(exist_ok=False)
sha = sha256(video.read_bytes()).hexdigest()
metadata = cv2.VideoCapture(str(video))
fps = metadata.get(cv2.CAP_PROP_FPS)
assert int(metadata.get(cv2.CAP_PROP_FRAME_COUNT)) == len(times)
metadata.release()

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
    cache = None
    if cache_path := os.environ.get("TRAINING_OBSERVATION_CACHE"):
        cache = gzip.open(cache_path,"rt",encoding="utf8")
        assert json.loads(next(cache))["source_sha256"]==sha
        def cached_read(image, frame_id, source, timestamp):
            record=json.loads(next(cache))
            assert record["frame_id"]==frame_id
            fields={name:Field(**value) for name,value in record["fields"].items()}
            if os.environ.get("AUDIT_AUTO_PLAY") and fields.get("surface",Field()).value=="table":
                from poker_ai_pro.replay_cues import normalized
                from poker_ai_pro.h5_831 import hero_card_backs,table_geometry
                from poker_ai_pro.replay_evidence import auto_play_seats
                canvas=normalized(image,(0,0,*H5_ENCODED_SIZE))
                if geometry:=table_geometry(canvas):
                    fields["hero.card_backs"]=Field(hero_card_backs(canvas),.90,reason="paired_red_dealt_card_backs")
                    fields["hand.auto_play"]=Field(auto_play_seats(canvas,geometry),.90,reason="avatar_auto_play_banner")
                    if os.environ.get("AUDIT_SUPPLEMENTAL_READS"):
                        from poker_ai_pro.replay_cues import add_supplemental_stacks,supplemental_money_fields
                        add_supplemental_stacks(canvas,geometry,fields)
                        fields=supplemental_money_fields(canvas,geometry,fields)
            return Observation(**(record|{"source_id":source,"capture_ns":timestamp,"fields":fields}))
        panel.vision.read=cached_read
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
                row=dict(frame=index,video_s=index/fps,capture_ns=times[index],source_sha256=sha,
                         hand=state.hand_id if state else None,street=state.street if state else None,
                         surface=status.get("surface"),hero=hero,pot=state.pot if state else None, cards=state.hero_cards if state else None,
                         state_status=state.status if state else None,
                         dealer=state.dealer if state else None, start_kind=getattr(state,"hand_start_kind",None))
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
        if cache is not None:
            cache.close()
        panel.close()
