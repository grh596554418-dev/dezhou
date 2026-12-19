from pathlib import Path
import json
root=Path("poker_ai_pro_reports")
stages={}
for version in ("v35_release","v36","v37","v38","v37_release"):
 p=root/f"20261211_002515_c52b363a_full_{version}"/"summary.json"
 stages[version]=json.loads(p.read_bytes())
base=stages["v35_release"]
def score(original,new):
 candidates=[w for w in new if w["street"]==original["street"]
             and w["start"]<=original["end"] and w["end"]>=original["start"]]
 return [dict(start=w["start"],end=w["end"],ev=w["ev"],reason=w["initial_reason"]) for w in candidates]
comparisons=[]
for w in base["details"]:
 comparisons.append(dict(original=w,stages={v:score(w,d["details"]) for v,d in stages.items()}))
summary={}
for v,d in stages.items():
 summary[v]={k:x for k,x in d.items() if k not in {"details","blocked"}}
 counts=summary[v]
 counts["v35_success_preserved"]=sum(w["original"]["ev"] is not None and any(e["ev"] is not None for e in w["stages"][v]) for w in comparisons)
 counts["v35_blocked_now_ev"]=sum(w["original"]["ev"] is None and any(e["ev"] is not None for e in w["stages"][v]) for w in comparisons)
 counts["v35_windows_without_overlap"]=sum(not w["stages"][v] for w in comparisons)
print(summary)
(root/"v37_all_stage_comparison.json").write_text(json.dumps(dict(summary=summary,windows=comparisons),ensure_ascii=False,indent=2),encoding="utf8")
