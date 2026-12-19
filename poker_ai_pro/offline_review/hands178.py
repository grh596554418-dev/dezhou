"""Video-only hand index. No joined action, identity or import authority."""
from contextlib import closing
from pathlib import Path
from typing import NamedTuple
import json

from .. import batch115
from ..history.store import connect
from . import handlinks261


class Frame(NamedTuple):
    ns: int
    dealer: int | None
    cards: tuple
    room: object
    layout: object
    boundary: bool
    pot: object
    collected: object
    folded: tuple
    board: tuple = ()


def read(obs):
    def field(key, minimum=.78):
        f = obs.fields.get(key)
        if f and f.confidence >= minimum and "conflict" not in (f.reason or ""):
            return f.value

    # A repeated dim pair is a visual landmark only. It is never fed to EV.
    cards = tuple(field(f"hero.{i}", .72) for i in (1, 2))
    labels = field("hand.action_labels") or ()
    board = tuple(field(f"board.{i}") for i in range(1,6))
    return Frame(obs.capture_ns, field("dealer"), cards if all(cards) and cards[0]!=cards[1] else (),
                 field("table_id") or field("identity.table_id"), field("layout.table_variant"),
                 bool(obs.status=="lobby" or field("identity.room_change") or field("hand.settlement_banner")
                      or field("hand.squid_settlement_animation")),
                 field("pot.total"), field("pot.collected"),
                 tuple(i for i,name in enumerate(labels,1) if name=="fold"), board)


def fragments(archive, *, edges=None):
    """Look up persisted boundaries, including deduplicated rows."""
    with closing(connect(archive.db, read_only=True)) as db:
        for key in dict.fromkeys(event["id"] for event in archive.events):
            result = db.execute("""SELECT h.raw_json,h.button_seat,h.board_raw,h.review_status
                FROM hands h JOIN sources s ON s.id=h.source_id
                WHERE h.id=? AND s.sha256=?""", (key,archive.sha256)).fetchone()
            if not result:
                raise ValueError("回放片段与录像不匹配")
            raw, dealer, board, status = result
            obj = json.loads(raw)
            if edges is not None:
                edges[key] = handlinks261.edge(obj)
            yield dict(id=key,start=obj["start"],end=obj["end_frame"],dealer=dealer,
                       terminal=obj["terminal_frames"],board=board,status=status,
                       reasons=obj["pending_reasons"],failure=obj.get("first_failure160"),
                       boundary=obj.get("capture93",{}).get("reason"))


def _bridge(frames, group, part, pair, edges, cues):
    prev = group["parts"][-1]
    a,b = prev["end"],part["start"]
    if (prev["terminal"] or prev["status"]!="pending" or part["status"]!="pending"
            or not prev["dealer"] or prev["dealer"]!=part["dealer"] or b<=a
            or part["boundary"] in handlinks261.HARD_CUTS
            or any(r in handlinks261.HARD_STOPS for r in prev.get("reasons",()))):
        return
    left,right=frames[a],frames[b]
    dt = (right.ns-left.ns)/1e9
    if not 0 < dt <= 30:
        return
    gap = frames[a:b+1]
    if (any(f.boundary for f in gap) or
            any(f.dealer and f.dealer!=prev["dealer"] for f in gap) or
            len({f.room for f in gap if f.room})>1 or len({f.layout for f in gap if f.layout})>1):
        return
    old = next((p["board"] for p in reversed(group["parts"]) if p["board"]), "")
    if old and not (part["board"]==old or part["board"].startswith(old+",")):
        return
    pairs = {f.cards for f in gap if f.cards} | {v for v in (group["pair"],pair) if v}
    if len(pairs)>1:
        return
    evidence = handlinks261.compare(group, part, gap, edges, cues)
    if evidence is False:
        return
    if evidence:
        return evidence
    if dt>15:
        return
    if left.cards and left.cards==right.cards:
        return "same_visible_pair"
    # Before cards turn face-up, require a common folded seat and a continuous
    # preflop pot, observed across a short bridge without missing clock time.
    if (dt<=3 and not old and not part["board"] and
            all(0<y.ns-x.ns<2_000_000_000 for x,y in zip(gap,gap[1:])) and
            left.collected is not None and left.collected==right.collected and
            left.pot is not None and right.pot is not None and left.pot<=right.pot and
            set(left.folded).intersection(right.folded)):
        return "same_fold_and_pot"


def group_parts(frames,parts,*,edges=None,cues=None):
    """Group for human review only. Keep every gap and every raw row."""
    groups=[]
    for part in sorted(parts,key=lambda p:(p["start"],p["end"],p["id"])):
        a,b=part["start"],part["end"]
        if not 0<=a<=b<len(frames):
            raise ValueError("片段超出录像范围")
        pairs={f.cards for f in frames[a:b+1] if f.cards}
        pair=next(iter(pairs)) if len(pairs)==1 else ()
        mixed=len(pairs)>1
        group=groups[-1] if groups else None
        reason=None
        if group and not mixed and not group["mixed"]:
            reason=_bridge(frames,group,part,pair,edges,cues)
        if not reason:
            group=dict(number=len(groups)+1,start=a,parts=[],links=[],pair=pair,mixed=mixed)
            groups.append(group)
        else:
            left=group["end"]
            group["links"].append(dict(left=left,right=a,reason=reason,
                gap_ns=frames[a].ns-frames[left].ns,
                interrupted=any(frames[i].ns-frames[i-1].ns>=2_000_000_000 for i in range(left+1,a+1))))
            group["pair"]=group["pair"] or pair
        group["parts"].append(part)
        group.update(end=b,status=part["status"],terminal_seen=bool(part["terminal"]))
    return groups


def candidate_groups(video, archive, frames):
    """Rebuild the review index from existing evidence without decoding again."""
    edges = {}
    parts = fragments(archive, edges=edges)
    cues = handlinks261.round_cues(Path(video).with_name("round157.jsonl"), len(frames))
    return group_parts(frames, parts, edges=edges, cues=cues)


def write(video,state,archive,frames):
    if len(frames)!=state["total"]:
        raise ValueError("录像手牌索引帧数不符")
    groups=candidate_groups(video,archive,frames)
    summary=dict(groups=len(groups),pending_groups=sum(g["status"]=="pending" for g in groups),
                 fragments=sum(len(g["parts"]) for g in groups))
    data=dict(schema=178,video_sha256=archive.sha256,frames_sha256=state["frames_sha256"],
              role="review_index_only",summary=summary,hands=groups)
    name="hands178-"+batch115._digest(data)[:16]+".json"
    path=Path(video).with_name(name)
    if not path.exists():
        batch115.publish(path,data)
    if batch115._digest(batch115.read(path))!=batch115._digest(data):
        raise ValueError("录像手牌索引回读不符")
    return dict(summary,path=str(path))


def summary(report):
    return (f"本场约 {report['groups']} 手 · {report['fragments']} 段 · "
            f"待审 {report['pending_groups']} 组")
