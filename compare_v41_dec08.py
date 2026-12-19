from pathlib import Path
import json,sys
root=Path("poker_ai_pro_reports")
truth=json.loads((root/"v41_dec08_truth.json").read_bytes())
versions={}
for version in ("v40","v41"):
    directory=root/f"20261208_012240_577d5758_full_{version}"
    rows=[json.loads(line) for line in (directory/"frames.jsonl").open(encoding="utf8")]
    assert [r["frame"] for r in rows]==list(range(truth["source_frames"]))
    remaining=[r for r in rows if r.get("start_kind")]
    matches=[]
    for label in truth["openings"]:
        f=label["frame"]
        dealer=label.get("readings",{}).get("dealer",{}).get("value")
        candidates=[row for row in remaining if f-3<=row["frame"]<=f+16 and row["street"]=="preflop"
                    and (dealer is None or row["dealer"]==dealer)]
        hit=min(candidates,key=lambda row:abs(row["frame"]-f),default=None)
        if hit is not None:remaining.remove(hit)
        delay=hit["frame"]-f if hit else None
        matches.append(dict(truth=label,detected=hit,delay_frames_from_visible_reference=delay,
                            delay_video_seconds=delay/2 if delay is not None else None))
    summary=json.loads((directory/"summary.json").read_bytes())
    versions[version]=dict(matched=sum(r["detected"] is not None for r in matches),
        missed=[r["truth"]["frame"] for r in matches if r["detected"] is None],
        falsely_classified_takeover=[r["detected"]["frame"] for r in matches
                   if r["detected"] and r["detected"]["start_kind"]=="takeover"],
        unpaired=remaining,late=[(r["truth"]["frame"],r["delay_frames_from_visible_reference"])
          for r in matches if r["delay_frames_from_visible_reference"] is not None and r["delay_frames_from_visible_reference"]>2],
        ev_windows=summary["ev_windows"], decision_windows=summary["windows"], details=matches)
old,new=[json.loads((root/f"20261208_012240_577d5758_full_{v}/summary.json").read_bytes())["details"] for v in versions]
overlap=[dict(original=w,matched_v41=[x for x in new if x["street"]==w["street"]
                                     and x["start"]<=w["end"] and x["end"]>=w["start"]]) for w in old]
report=dict(truth=truth,versions=versions,decision_window_overlap=overlap)
(root/"v41_dec08_boundaries.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
for version,d in versions.items():print(version,{k:v for k,v in d.items() if k!="details"})
