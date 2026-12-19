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
from time import monotonic,sleep
from PIL import Image

root = Path.cwd()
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
                replay_cues=True,identity_db=root/"poker_ai_pro_history.sqlite",live_log=out/"panel.jsonl",g54_bundle=None,ldplayer_training=True)

baseline=root/"poker_ai_pro_reports"/f"{session.name}_full_v43_release"/"summary.json"
slots=set()
for w in json.loads(baseline.read_bytes())["details"]:
    slots.update(range(max(0,w["start"]-1), min(len(times),w["end"]+2)))
window=tk.Tk()
window.withdraw()
with patch.object(module,"source_frames",frames):
    panel=module.Panel(window,flags,None,None)
    calculate = panel.training_advice.timed_calculate

    def trace_calculate(record, db, image, metadata, queued):
        frame = record["input_snapshot"]["replay"]["frame"]
        started = monotonic()
        cpu = time.thread_time()
        try:
            return calculate(record, db, image, metadata, queued)
        finally:
            if frame in {1979, 2687, 4715}:
                with (out/"worker_focus.jsonl").open("a",encoding="utf8") as trace:
                    trace.write(json.dumps(dict(frame=frame,queued=queued,started=started,
                                                finished=monotonic(),cpu_seconds=time.thread_time()-cpu))+"\n")
    panel.training_advice.timed_calculate = trace_calculate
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
                from poker_ai_pro.h5_831 import hero_card_backs,hero_cards,table_geometry
                from poker_ai_pro.replay_evidence import auto_play_seats
                canvas=normalized(image,(0,0,*H5_ENCODED_SIZE))
                if geometry:=table_geometry(canvas):
                    if os.environ.get("AUDIT_HERO_READS"):
                        hero_cards(canvas, lambda value, score, rect, why:
                                   Field(value, score, tuple(map(int, rect)), why), fields)
                    if os.environ.get("AUDIT_STACK_READS") and geometry=="compact":
                        from poker_ai_pro.h5_stacks import stack_boxes, shifted_compact_stack
                        for seat in (1,7,8):
                            main=f"seat.{seat}.stack"
                            if fields[main].value is not None:
                                continue
                            adjusted=shifted_compact_stack(canvas,seat,stack_boxes(geometry)[seat-1])
                            if adjusted:
                                amount, rect=adjusted
                                fields[main]=Field(amount,.90,rect,"stack_plate_glyphs_agree")
                                fields[f"seat.{seat}.occupied"]=Field(True,.90,rect,"stack_visible")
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
        with (out/"frames.jsonl").open("w",encoding="utf8",buffering=1) as log, (out/"display_transitions.jsonl").open("w",encoding="utf8",buffering=1) as changes:
            previous_text=None
            last_arrival=None
            def sample_display(frame):
                global previous_text
                window.update()
                text=panel.training_text.cget("text")
                if text!=previous_text:
                    changes.write(json.dumps(dict(frame=frame,monotonic=monotonic(),text=text,
                                      has_ev=bool(panel.training_advice.rendered)),ensure_ascii=False)+"\n")
                    previous_text=text
            for index in range(len(times)):
                if index and index in slots:
                    gap=(times[index]-times[index-1])/1e9
                    due=last_arrival+gap
                    while monotonic()<due:
                        sample_display(index-1)
                        sleep(min(.015,max(0,due-monotonic())))
                last_arrival=monotonic()
                result=None
                if not panel.advance():
                    raise ValueError(f"Panel stopped at {index}")
                obs,state,actual,_=panel.review_input or (None,None,index,None)
                assert actual==index
                status=panel.latest.get("status",{}) if panel.latest else {}
                hero=bool(state and state.hero_to_act is True)
                row=dict(frame=index,video_s=index/fps,capture_ns=times[index],source_sha256=sha,
                         arrival_monotonic=last_arrival,scheduled_original_interval=index in slots,
                         hand=state.hand_id if state else None,street=state.street if state else None,
                         surface=status.get("surface"),hero=hero,pot=state.pot if state else None,
                         dealer=state.dealer if state else None,start_kind=getattr(state,"hand_start_kind",None))
                if result:
                    row.update({k:result.get(k) for k in ("ledger_status","decision_status","failure_reason","legal_actions")})
                log.write(json.dumps(row,ensure_ascii=False)+"\n")
                sample_display(index)
            panel.clear_training()
            sample_display(len(times)-1)
    finally:
        if cache is not None:
            cache.close()
        panel.close()
