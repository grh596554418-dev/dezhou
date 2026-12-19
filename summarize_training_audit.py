"""Summarize contiguous hero turns, including their first failed and ready frames."""
import collections
import itertools
import json
from pathlib import Path
import sys

for filename in sys.argv[1:]:
    path=Path(filename)
    with path.open(encoding="utf8") as stream:
        rows=list(map(json.loads,stream))
    assert len(rows) in (2160,4984) and [row["frame"] for row in rows]==list(range(len(rows))), path
    windows=[]
    for key, group in itertools.groupby(rows,lambda row:(row["hand"],row["street"]) if row["hero"] else None):
        run=list(group)
        if key is None:
            continue
        first=next((row for row in run if row.get("failure_reason")),None)
        ready=next((row["frame"] for row in run if row.get("ledger_status")=="READY"),None)
        ev=next((row["frame"] for row in run if row.get("ev")),None)
        reason=next((row["ev_error"] for row in run if row.get("ev_error")),None)
        windows.append(dict(hand=key[0],street=key[1],start=run[0]["frame"],end=run[-1]["frame"],
                            initial_reason=first and first["failure_reason"],reason_frame=first and first["frame"],
                            ready=ready,ev=ev,ev_error=reason))
    misses=collections.defaultdict(list)
    for item in windows:
        if item["ev"] is None:
            reason=item["ev_error"] or item["initial_reason"] or "No complete engine input"
            misses[reason].append(item)
    summary=dict(frames=len(rows),tracked_hand_ids=len(set(row["hand"] for row in rows)-{None}),
                 non_action_frames=sum(not row["hero"] for row in rows),windows=len(windows),
                 ev_windows=sum(item["ev"] is not None for item in windows),
                 formal_suggestions=sum(row.get("decision_status")=="DECISION_READY" for row in rows),
                 blocked={reason:dict(hands=len({item["hand"] for item in items}),windows=len(items),
                                      first_frames=[item["start"] for item in items])
                          for reason,items in misses.items()},
                 details=windows)
    path.with_name("summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    print(path.parent.name,{key:value for key,value in summary.items() if key not in ("details","blocked")})
