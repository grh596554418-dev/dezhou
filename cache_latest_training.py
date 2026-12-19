"""Decode the source once using the same vision class as the replay panel."""
from dataclasses import asdict
import gzip,hashlib,json
from pathlib import Path
import cv2
from PIL import Image
from poker_ai_pro.calibration import H5_831,H5_ENCODED_SIZE
from poker_ai_pro.replay_cues import ReplayVision
source=Path("live_recordings/20261211_002515_c52b363a/video.mp4")
reports=Path("poker_ai_pro_reports")
output=reports/"v36_latest_visual_cache.jsonl.gz"
with source.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
capture=cv2.VideoCapture(str(source))
vision=ReplayVision(H5_831,None,None,(0,0,*H5_ENCODED_SIZE),read_table_id=False,nickname_ocr=False)
with gzip.open(output.with_suffix(".partial"),"wt",encoding="utf8",compresslevel=3) as log:
 log.write(json.dumps(dict(source_sha256=digest,configuration="H5_831 desktop, no nickname OCR"))+"\n")
 for index in range(4984):
  ok,frame=capture.read()
  if not ok:raise ValueError(index)
  with Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)) as im:
   observation=vision.read(im,f"desktop:{index}","desktop",index*500_000_000)
  log.write(json.dumps(asdict(observation),ensure_ascii=False)+"\n")
 assert not capture.read()[0]
output.with_suffix(".partial").replace(output)
