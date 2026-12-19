from pathlib import Path
import json
import sys
reports=Path("poker_ai_pro_reports")
labels=json.loads((reports/"v36_manual_boundaries.json").read_bytes())
manual=[x for x in labels["openings"] if x["first"]!=3354]
summary={}
target=sys.argv[1] if len(sys.argv)>1 else "v36"
for tag,folder in (("v35","v35_release"),(target,target)):
    p=reports/f"20261211_002515_c52b363a_full_{folder}/frames.jsonl"
    rows=[json.loads(line) for line in p.open(encoding="utf8")]
    assert [x["frame"] for x in rows]==list(range(4984))
    starts={}
    for row in rows:
        if row["hand"]:
            starts.setdefault(row["hand"],row)
    remaining=list(starts.values())
    matches=[]
    for label in manual:
        candidates=[r for r in remaining if label["first"]<=r["frame"]<=label["last"]+8]
        chosen=next((r for r in candidates if r["street"]=="preflop"),None)
        if chosen: remaining.remove(chosen)
        matches.append(dict(manual=label,matched=chosen,
                            delay_lower_frames=max(0,chosen["frame"]-label["last"]) if chosen else None,
                            delay_upper_frames=chosen["frame"]-label["first"] if chosen else None))
    negatives=[]
    for label in labels["negative"]:
        events=[r for r in remaining if label["first"]<=r["frame"]<=label["last"]]
        negatives.append(dict(manual=label,events=events))
    summary[tag]=dict(source_frames=len(rows),tracker_starts=len(starts),
        manual_count=len(matches),matched_count=sum(x["matched"] is not None for x in matches),
        opening_count=sum(r.get("start_kind")=="opening" for r in starts.values()),
        takeover_count=sum(r.get("start_kind")=="takeover" for r in starts.values()),
        negatives_clear=sum(not x["events"] for x in negatives), negatives_total=len(negatives),
        matched=matches,negatives=negatives,unmatched_tracker_events=remaining)
p=reports/f"{target}_boundary_comparison.json"
p.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
for tag,data in summary.items():
    print(tag,{k:v for k,v in data.items() if not isinstance(v,list)})
