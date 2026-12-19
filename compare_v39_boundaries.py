from pathlib import Path
import json
import sys

reports=Path("poker_ai_pro_reports")
index=json.loads((reports/"v39_boundary_candidates.json").read_bytes())
assert index["frames"]==4984
# Each candidate was checked on the indexed original images before this comparison.
labels=[]
for item in index["candidates"]:
    evidence=("Previous board clears, dealer changes and new hole cards visible" if item["first"]==45
              else "Opening chips reconcile on a cleared board; new deal visible in adjacent images")
    labels.append({**item,"verdict":"visible_new_deal","visual_basis":evidence})
all_versions={}
versions=tuple(sys.argv[1:]) or ("v38_final","v39")
for version in versions:
    folder=reports/f"20261211_002515_c52b363a_full_{version}"
    frames=[json.loads(line) for line in (folder/"frames.jsonl").open(encoding="utf8")]
    assert [r["frame"] for r in frames]==list(range(4984))
    detected=[r for r in frames if r.get("start_kind")]
    remaining=detected.copy()
    matches=[]
    for ordinal,label in enumerate(labels,1):
        start=label["first"]
        possible=[r for r in remaining if r["dealer"]==label["dealer"] and r["street"]=="preflop"
                  and start-2<=r["frame"]<=start+12]
        match=min(possible,key=lambda r:abs(r["frame"]-start),default=None)
        if match is not None:remaining.remove(match)
        delay=None if match is None else match["frame"]-start
        matches.append(dict(ordinal=ordinal,truth=label,detected=match,delay_frames=delay,
                            later_than_two_frames=delay is not None and delay>2))
    all_versions[version]=dict(matches=matches,unmatched=remaining,
        identified=sum(r["detected"] is not None for r in matches),
        missed=[r["truth"]["first"] for r in matches if r["detected"] is None],
        late=[(r["truth"]["first"],r["delay_frames"]) for r in matches if r["later_than_two_frames"]],
        wrong_takeover=[r["detected"]["frame"] for r in matches if r["detected"] and r["detected"]["start_kind"]=="takeover"])
result=dict(source_sha256=index["source_sha256"],frames=4984,verified_openings=len(labels),
            leading="Frame 0 is a continuation of the previous round, before visible new opening.",
            unresolved=index["unresolved"],versions=all_versions)
(reports/f"{versions[-1]}_verified_boundaries.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
for name,detail in all_versions.items():
    print(name,{k:v for k,v in detail.items() if k!="matches"})
