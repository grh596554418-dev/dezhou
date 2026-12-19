"""Plan read-only review using capture time, not media FPS or hand numbers.

All ranges are inclusive. C frames belong to continuous176 and M frames to
video.mp4. These reads are evidence only, never an instruction to import.
"""
from bisect import bisect_left, bisect_right
from contextlib import closing
from pathlib import Path
import json

from .. import batch115 as files
from . import archive82, continuous176

RULE = "261.1"


def ranges(indices, breaks=()):
    spans = []
    for i in indices:
        if spans and spans[-1][1]+1 == i and i not in breaks:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return spans


def _interruptions(clocks):
    return [i for i, (x, y) in enumerate(zip(clocks, clocks[1:]), 1)
            if not (0 < y[0]-x[0] < 2_000_000_000 and y[1] == x[1]+1 and x[2:] == y[2:])]


def _cuts(groups):
    # On old sealed indexes the two sides may still be in separate groups.
    # Probe a gap between same-button fragments, never merge or relabel them.
    stops = {"room_changed","room_glyphs_changed","layout_changed","left_table",
             "reoccupied_seat","lineup_changed"}
    prev = None
    for group in sorted(groups, key=lambda g: g["start"]):
        for part in group["parts"]:
            if (prev and prev.get("dealer") and prev["dealer"] == part.get("dealer")
                    and not prev["terminal"] and prev["end"] < part["start"]
                    and prev.get("status","pending") == part.get("status","pending") == "pending"
                    and part.get("boundary") not in stops and not any(
                        r.removeprefix("capture93_") in stops for r in prev["reasons"])):
                yield prev["end"], part["start"]
            prev = part


def plan(groups, times, clocks, budget):
    """Deduplicate before charging the budget. Never cover an auxiliary break."""
    if type(budget) != int or budget < 0:
        raise ValueError("复核帧数异常")
    stamps = [row[0] for row in clocks]
    boundaries = _interruptions(clocks)
    if any(b <= a for a,b in zip(times,times[1:])) or any(
            b <= a for a,b in zip(stamps,stamps[1:])):
        raise ValueError("复核时间轴异常")
    breaks = set(boundaries)
    # Insertion order is priority. Later review pages retain the same order.
    order = {}
    bridges = []
    failed = []
    tasks = []

    def interrupted(a,b):
        return bisect_right(boundaries,a) != bisect_right(boundaries,b)

    def add(a,b):
        order.update(dict.fromkeys(range(a,b+1)))

    for a,b in _cuts(groups):
        # Strictly inside the two M timestamps, plus a pair of reliable
        # context frames on each side. Preserve acquisition discontinuities.
        start = bisect_right(stamps,times[a])
        end = bisect_left(stamps,times[b])-1
        link = dict(left=a,right=b,first=start,last=end)
        bridges.append(link)
        if not start or end+1 >= len(stamps):
            link["reason"] = "uncovered"
        elif (interrupted(start-1,end+1) or times[a]-stamps[start-1] >= 2_000_000_000
              or stamps[end+1]-times[b] >= 2_000_000_000):
            link["reason"] = "source_break"
        else:
            lo = start-1
            hi = end+1
            if lo and lo not in breaks:
                lo -= 1
            if hi+1 < len(stamps) and hi+1 not in breaks:
                hi += 1
            add(lo,hi)
            link["context"] = [lo,hi]

    def priority(g):
        reasons = {r for p in g["parts"] for r in p["reasons"]}
        return (not any("gap" in x for x in reasons),"opening_missing" not in reasons,
                not g["terminal_seen"],g["start"])

    for g in sorted(groups,key=priority):
        a,b = g["start"],g["end"]
        start = max(0,a-2)
        end = min(len(times)-1,b+8)
        lo = bisect_left(stamps,times[start])
        hi = bisect_right(stamps,times[end])-1
        if lo >= hi or stamps[lo] > times[a] or stamps[hi] < times[b]:
            why = "uncovered"
        elif interrupted(lo,hi):
            why = "source_break"
        elif hi-lo <= end-start:
            why = "no_extra_frames"
        else:
            tasks.append((g["number"],lo,hi))
            # A full-hand window can monopolise the budget. First get the
            # payout and the first failed observation in every readable hand.
            add(max(lo,bisect_left(stamps,times[b])-2),hi)
            for part in g["parts"]:
                i = (part.get("failure") or {}).get("frame")
                if type(i) is int and a <= i <= b:
                    j = bisect_left(stamps,times[i])
                    add(max(lo,j-2),min(hi,j+2))
            continue
        failed.append(dict(number=g["number"],reason=why))

    for _,lo,hi in tasks:
        add(lo,hi)
    priority_order = list(order)
    selected = set(priority_order[:budget])
    for link in bridges:
        link["frames"] = max(0,link["last"]-link["first"]+1)
        link["selected"] = sum(i in selected for i in range(link["first"],link["last"]+1))
    for n,lo,hi in tasks:
        missing = ranges(i for i in range(lo,hi+1) if i not in selected)
        if missing:
            failed.append(dict(number=n,reason="budget",missing=missing,
                               selected=hi-lo+1-sum(b-a+1 for a,b in missing)))
    return dict(rule=RULE,windows=ranges(sorted(selected),breaks),deferred=failed,
                bridges=bridges,remaining=ranges(priority_order[budget:],breaks))


def _source(video,report):
    """Bind a continuation to an immutable first-pass report and both seals."""
    state = json.loads(archive82.state_path(video).read_bytes())
    archive82.verify_files(video,state)
    data = files.read(report)
    root = files._digest(data)
    if (report.parent.resolve() != video.parent.resolve()
            or report.name != "review182-"+root[:16]+".json"
            or data.get("rule") != RULE or data.get("role") != "secondary_review_only"
            or any(data.get(k) != state[k] for k in ("video_sha256","frames_sha256","total"))):
        raise ValueError("复读进度与原始清单不匹配")
    seal = continuous176.verify(video,state)
    if data["mode"] == "continuous":
        if not seal or any(data[k] != seal[k] for k in ("movie_sha256","index_sha256","count")):
            raise ValueError("复读进度与连续录像不匹配")
    elif seal:
        raise ValueError("复读来源发生变化")
    return state,data,root,seal


def resume(video,report,decode,extract,*,budget):
    """One low-load page, no DB access. A crash replays only uncommitted work.

    A new page is atomically published after revalidation. Repeating the same
    command checks the chain and picks up at the first unread frame.
    """
    if type(budget) != int or not 1 <= budget <= 512:
        raise ValueError("单页续读帧数应为 1 至 512")
    video,report = Path(video),Path(report)
    state,data,root,seal = _source(video,report)
    clocks = list(continuous176.rows(video)) if seal else []
    times = {"C":[row[0] for row in clocks], "M":[ns for ns,_ in archive82.read_evidence(video,state)]}
    breaks = set(_interruptions(clocks))
    pending = []
    for key,spans in (("C",data.get("remaining",[])),("M",data.get("remaining_primary",[]))):
        for a,b in spans:
            if type(a)!=int or type(b)!=int or not 0<=a<=b<len(times[key]):
                raise ValueError("复读区间超出时间轴")
            pending.extend((key,i) for i in range(a,b+1))
    if len(set(pending)) != len(pending):
        raise ValueError("重复复读区间")

    def validate(page,expected):
        if (page.get("rule") != RULE or page.get("role") != "secondary_review_only"
                or page.get("root") != root or page.get("previous") != previous
                or page.get("offset") != cursor or not 1 <= len(page["rows"]) <= 512
                or len(page["rows"]) > len(expected)):
            raise ValueError("续读检查点不完整")
        for row,(stream,i) in zip(page["rows"],expected):
            if (row["stream"],row["frame"],row["capture_ns"]) != (stream,i,times[stream][i]):
                raise ValueError("续读帧与来源不一致")

    cursor,previous = 0,root
    while cursor < len(pending):
        path = video.with_name(f"review261-{root[:24]}-{cursor}.json")
        if not path.exists():
            break
        page = files.read(path)
        validate(page,pending[cursor:cursor+512])
        previous = files._digest(page)
        cursor += len(page["rows"])
    if cursor == len(pending):
        return dict(status="completed",scanned=0,remaining=0)

    batch = pending[cursor:cursor+budget]
    rows = {}
    for stream,source in (("C",video.with_name(continuous176.MOVIE)),("M",video)):
        indices = sorted(i for key,i in batch if key==stream)
        if not indices:
            continue
        with closing(decode(source,indices,times[stream],1)) as reads:
            for i,_,obs,_ in reads:
                rows[stream,i] = dict(extract(i,obs),stream=stream)
    page = dict(rule=RULE,role="secondary_review_only",root=root,previous=previous,
                offset=cursor,rows=[rows[item] for item in batch],
                continuous=ranges(sorted(i for key,i in batch if key=="C"),breaks),
                primary=ranges(sorted(i for key,i in batch if key=="M")))
    validate(page,batch)
    if _source(video,report)[2] != root:
        raise ValueError("复读期间来源发生变化")
    files.publish(path,page)
    if files._digest(files.read(path))!=files._digest(page):
        raise ValueError("复读检查点回读失败")
    left = len(pending)-cursor-len(batch)
    return dict(status="queued" if left else "completed",scanned=len(batch),
                remaining=left,path=str(path))
