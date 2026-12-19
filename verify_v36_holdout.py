from dataclasses import asdict
import importlib.util
import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from poker_ai_pro.observation import Field,Observation
from poker_ai_pro.state import StateTracker
from verify_multihand_boundaries import extract

reports=Path("poker_ai_pro_reports")
labels=json.loads((reports/"multihand_boundary_labels.json").read_bytes())
video=Path("C:/Users/Administrator/Desktop/111/poker_recorder/sessions/20261201_232726/video.mp4")
from poker_ai_pro.audit import hash_file
assert hash_file(video)==labels["source_sha256"]
frames=extract(video,labels,reports/("v40_holdout_observations.json" if "v40" in sys.argv else "v36_holdout_observations.json"))
target=sys.argv[1] if len(sys.argv)>1 else "v36"
with TemporaryDirectory() as folder,ZipFile("panel_backups/Poker_AI_Pro_Live_v35.zip") as archive:
    old_path=Path(folder)/"state35.py"
    old_path.write_bytes(archive.read("poker_ai_pro/state.py"))
    spec=importlib.util.spec_from_file_location("state35",old_path)
    old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    results={}
    for tag,klass in (("v35",old.StateTracker),(target,StateTracker)):
        tracker=klass(require_table_id=False)
        seen=set(); starts=[]
        for row in frames:
            obs=row["observation"]
            fields={k:Field(**v) for k,v in obs["fields"].items()}
            state=tracker.apply(Observation(**(obs|{"fields":fields})))
            if state.hand_id and state.hand_id not in seen:
                seen.add(state.hand_id)
                starts.append(dict(frame=row["index"],dealer=state.dealer,street=state.street,
                                   kind=getattr(state,"hand_start_kind",None)))
        results[tag]=starts
(report:=reports/f"{target}_holdout_boundaries.json").write_text(json.dumps(dict(labels=labels,results=results),indent=2),encoding="utf8")
print(results)
