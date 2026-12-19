import json,sys
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from datetime import datetime,timedelta,timezone
from tempfile import TemporaryDirectory

root=Path(__file__).resolve().parent
version=sys.argv[1]
temp=TemporaryDirectory()
if version=="31":
    with ZipFile(root/"panel_backups/Poker_AI_Pro_Live_v31.zip") as archive:
        archive.extractall(temp.name)
    sys.path.insert(0,temp.name)
from poker_ai_pro.g54_conditioning import HandProfileSnapshot
from poker_ai_pro.g54_offline_tree import evaluate

reports=root/"poker_ai_pro_reports"
session=root/"live_recordings/20261208_012240_577d5758"
source=sha256((session/"video.mp4").read_bytes()).hexdigest()
times=[json.loads(line)[0] for line in (session/"frames.jsonl").open(encoding="utf8")]
windows=json.loads((reports/"v28_full_v29/summary.json").read_bytes())["details"]
wanted={w["ev"] for w in windows if w["ev"] is not None}
original={}
recorded={}
for path,destination in ((reports/"v28_full_v29/panel.p2g54.jsonl",recorded),
                         (session/"p2g54_decisions.jsonl",original)):
    for line in path.open(encoding="utf8"):
        record=json.loads(line)
        replay=(record.get("input_snapshot") or {}).get("replay") or {}
        if record["ledger_status"]=="READY":
            destination[replay["frame"]]=record
prior = HandProfileSnapshot()
db=root/"poker_ai_pro_history.sqlite"
result={}
for frame in sorted(wanted):
    record=original.get(frame,recorded[frame])
    replay=record["input_snapshot"]["replay"]
    cutoff=replay["timestamp"] if frame in original else (
        datetime.fromisoformat("2026-12-08T01:22:40+08:00")+timedelta(seconds=(times[frame]-times[0])/1e9)
    ).astimezone(timezone.utc).isoformat()
    replay.update(source_sha256=source,source_basis="original_video_sha256",timestamp=cutoff)
    snap=prior.pin(db,replay["hand_id"],cutoff)
    result[frame]=evaluate(record,history_db=db,profile_snapshot=snap,samples=2400,seed=21)
assert len(result)==14
prior.db.close()
(reports/f"v32_comparison_v{version}.json").write_text(json.dumps(result,indent=2),encoding="utf8")
