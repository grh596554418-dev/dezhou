"""Offline, redacted squid evidence audit on the frozen V100 cohort.

Run with python -B video101.py SOURCE_ROOT. No recommendations, history updates,
or replay input changes. All decisions are evaluated before any adjacent image.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
from PIL import Image

from poker_ai_pro.calibration import H5_831, H5_ENCODED_SIZE
from poker_ai_pro.observation import Field
from poker_ai_pro.participation86 import resolve
from poker_ai_pro.replay_cues import ReplayVision
from poker_ai_pro.squid86 import BADGES, COUNTERS, SEATS, SquidEvidence
from build61 import COUNTERS as COUNTER_SHA, checked
from replay60 import paths
from windows75 import digest, iter_corrected, verify

REPORTS = Path(__file__).resolve().parent / "poker_ai_pro_reports"
ACCEPTED = {"all_visible", "one_obscured_conservation"}


def decode(video, meta, index):
    """A single, independent raw RGB frame. No prior names or badge cache."""
    entry = meta[index]
    assert entry["frame"] == index and entry["source_sha256"] == meta[0]["source_sha256"]
    assert video.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = video.read()
    assert ok and int(video.get(cv2.CAP_PROP_POS_FRAMES)) == index+1
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fingerprint = sha256(rgb.tobytes()).hexdigest()
    reader = ReplayVision(H5_831, None, None, (0, 0, *H5_ENCODED_SIZE),
                          read_table_id=False, nickname_ocr=False)
    with Image.fromarray(rgb) as frame:
        obs = reader.read(frame, f"desktop:{index}", "desktop", entry["capture_ns"])
    assert obs.frame_id == f"desktop:{index}" and obs.capture_ns == entry["capture_ns"]
    return obs, fingerprint


def direct(obs):
    """Retain the actual detector outputs separately from any badge imputation."""
    field = lambda name: obs.fields.get(name, Field())
    counter = field("squid.remaining")
    badges = [field(f"squid.seat.{s}") for s in SEATS]
    owners = [b.value if b.value in BADGES and b.reason in BADGES[b.value]
              and .78 <= b.confidence <= 1 else None for b in badges]
    remaining = (counter.value if counter.reason in COUNTERS and .78 <= counter.confidence <= 1
                 and type(counter.value) is int and 1 <= counter.value <= 8 else None)
    return dict(status=obs.status, surface=field("surface").value, dealer=field("dealer").value,
                hero_controls=field("hero.to_act").value, remaining=remaining, counter=asdict(counter),
                badges=[dict(seat=s, **asdict(b)) for s,b in zip(SEATS,badges,strict=True)],
                owners=owners, visible_holders=[s for s in SEATS if owners[s-1]=="present"],
                unknown=[s for s in SEATS if owners[s-1] is None],
                occupied=[field(f"seat.{s}.occupied").value for s in SEATS],
                not_dealt=[s for s in SEATS if field(f"seat.{s}.not_dealt").value is True])


def historical(state, owners, remaining):
    previous = state["squid_owners"]
    return dict(owners=previous, remaining=state["squid_remaining"],
                changes=[s for s in SEATS if previous[s-1] != owners[s-1]],
                conflicts=[s for s in SEATS if previous[s-1] is not None
                           and owners[s-1] is not None and previous[s-1] != owners[s-1]],
                counter_match=remaining == state["squid_remaining"])


def evaluate(item, snapshot, old, meta, video):
    """Use only this frame plus an already verified decision-time ledger."""
    verify(snapshot)  # Rebind state, route, action legality, money, and seat order.
    state, rep = snapshot["state"], snapshot["replay"]
    index = item["last_frame"]
    info = meta[index]
    assert digest(snapshot) == item["input"] and index == rep["frame"] == item["frames"][-1]
    assert info["hand"] == state["hand_id"] == rep["hand_id"]
    assert info["street"] == state["street"] and info["dealer"] == state["dealer"]
    assert rep["game"] == "classic-squid" and rep["hero_seat"] == 1
    assert rep["legal_rule_profile"]["status"] == "VERIFIED"
    dealt = rep["legal_rule_profile"]["clockwise_dealt_seats"]
    obs, fingerprint = decode(video, meta, index)
    assert state["evidence"] == obs.frame_id and rep["source_basis"] == "capture_frame_sha256"
    assert fingerprint == rep["source_sha256"] == old["replay"]["source_sha256"]
    raw = direct(obs)
    assert raw["dealer"] == state["dealer"] and raw["surface"] == "table"
    # Pass fresh instances. No badge or table history from previous frames.
    args = obs, state["table_id"], state["hand_id"]
    unaided = SquidEvidence().update(*args, ante=rep["ante"])
    audit = SquidEvidence().update(*args, ante=rep["ante"], dealt=dealt)
    assert audit["frame"] == obs.frame_id and audit["hand"] == state["hand_id"]
    owners, remaining = list(audit["owners"]), audit["remaining"]
    assert raw["remaining"] == remaining
    assert all(v is None or owners[s-1] == v for s,v in enumerate(raw["owners"],1))
    valid = audit["reason"] in ACCEPTED
    if valid:
        assert sorted(dealt)==list(SEATS) and owners.count("present")+remaining==8
        assert all(v in BADGES for v in owners)
    restored = [e["seat"] for e in audit["recoveries"]]
    if restored:
        assert restored == raw["unknown"] and len(restored)==1 and valid
        assert audit["recoveries"][0]["source_frame"] == obs.frame_id
    # Confirm the existing round gate independently. This local copy neither
    # modifies the verified snapshot nor enters any policy/range calculation.
    state_view = SimpleNamespace(**dict(state, squid_owners=owners, squid_remaining=remaining))
    _, gate = resolve(state_view, dict(rep,squid_evidence86=audit), dealt, rep["blinds"][1])
    assert digest(snapshot) == item["input"]
    frozen = historical(state, owners, remaining)
    candidate = valid and not frozen["conflicts"] and frozen["counter_match"] and gate["status"]=="verified"
    return dict(session=item["session"], frame=index, first_frame=item["first_frame"],
                original_level=item["level"], input_sha256=item["input"], hand=state["hand_id"],
                street=state["street"], dealer=state["dealer"], hero=rep["hero_seat"],
                frame_rgb_sha256=fingerprint, capture_ns=obs.capture_ns, verified_dealt=dealt,
                raw=raw, without_ledger=unaided["reason"], with_ledger=audit["reason"],
                dealt_basis=audit["dealt_basis"], owners=owners, remaining=remaining,
                restored=restored, gate=gate["reason"], eligible=candidate,
                v47=historical(old["state"], owners, remaining), v100=frozen)


def historical_check(row, counter, video, meta):
    """Re-read the raw hero badge named by v60. Do not reclassify a cold start."""
    first = int(counter["evidence"].rsplit(":",1)[1])
    info = meta[first]
    age = row["capture_ns"]-info["capture_ns"]
    assert 0 < age <= 12_000_000_000 and first < row["frame"]
    assert info["hand"] == row["hand"] and counter["seat1"] == row["v100"]["owners"][0]
    obs, fingerprint = decode(video,meta,first)
    raw = direct(obs)
    visible = raw["owners"][0] == counter["seat1"] and raw["surface"] == "table"
    return dict(frame=first,age_ns=age,frame_rgb_sha256=fingerprint,hero_badge=raw["badges"][0],
                same_button=info["dealer"] == raw["dealer"] == row["dealer"],
                same_counter=raw["remaining"] == row["remaining"], hero_confirmed=visible,
                used_for_single_frame=False)


def independent_check(row, video, meta):
    """Read the next frame as an external check, never as a decision input."""
    index = row["frame"]+1
    info = meta[index]
    gap = info["capture_ns"]-row["capture_ns"]
    same = (info["hand"] == row["hand"] and info["street"] == row["street"]
            and info["dealer"] == row["dealer"] and info["surface"] == "table"
            and 0 < gap < 2_000_000_000)
    result = dict(frame=index, delta_ns=gap, same_hand_street_button=same,
                  used_for_decision=False, confirmed=False)
    if not same:
        return result
    obs, fingerprint = decode(video, meta, index)
    raw = direct(obs)
    audit = SquidEvidence().update(obs,None,row["hand"],dealt=row["verified_dealt"])
    clear = (audit["reason"]=="all_visible" and not raw["unknown"] and not audit["recoveries"]
             and raw["dealer"] == row["dealer"] and info["hero"] is False
             and raw["hero_controls"] is not True)
    match = raw["owners"] == row["owners"] and raw["remaining"] == row["remaining"]
    hero = row["hero"]
    return dict(result, frame_rgb_sha256=fingerprint, owners=raw["owners"],
                remaining=raw["remaining"], hero_badge=raw["badges"][hero-1],
                reason=audit["reason"], fully_direct=clear, confirmed=clear and match)


def run(root):
    if not __debug__:
        raise RuntimeError("Run without -O to enforce ledger and frame assertions")
    cv2.setNumThreads(1)
    blob = (REPORTS/"windows100.json").read_bytes()
    frozen = json.loads(blob)
    items = frozen["runs"]
    assert frozen["version"] == 100 and len(items)==110
    targets = {(i["session"],i["last_frame"]) for i in items}
    # iter_corrected verifies frozen v47 tables and the v60 counter evidence.
    snapshots = {(s,i):record["input_snapshot"] for s,i,record in iter_corrected(root)
                 if (s,i) in targets}
    assert len(snapshots) == len(items)
    sources = {s:paths(root,s) for s in ("a","b")}  # Also verify both original video digests.
    rows = []
    for label,(path,meta,logs) in sources.items():
        video = cv2.VideoCapture(str(path))
        try:
            for item in items:
                if item["session"] == label:
                    i = item["last_frame"]
                    rows.append(evaluate(item,snapshots[label,i],logs[i]["input_snapshot"],meta,video))
        finally:
            video.release()
    assert len(rows) == len(items)
    blocked = [r for r in rows if r["original_level"]=="blocked"]
    recovered = [r for r in blocked if r["eligible"]]
    assert len(blocked)==29
    counters = {(batch["label"],item["frame"]):item
                for batch in json.loads(checked(REPORTS/"counters60.json",COUNTER_SHA))
                for item in batch["items"]}
    # No other image enters the single-frame analysis above.
    for label,(path,meta,_) in sources.items():
        video = cv2.VideoCapture(str(path))
        try:
            for row in rows:
                if row["session"] != label:
                    continue
                original = counters[label,row["frame"]]
                if original["seat1"] is not None:
                    row["prior_audit_only"] = historical_check(row,original,video,meta)
                elif row["original_level"] == "blocked" and row["eligible"]:
                    row["adjacent_audit_only"] = independent_check(row,video,meta)
        finally:
            video.release()
    prior = [r for r in rows if "prior_audit_only" in r]
    historical_only = [r for r in rows if r["original_level"]=="B" and not r["eligible"]]
    summary = dict(groups=len(rows), rgb_hash_verified=len(rows), blocked=len(blocked),
                   current_reason=Counter(r["with_ledger"] for r in rows),
                   previous_gate=Counter(r["without_ledger"] for r in rows),
                   blocked_reason=Counter(r["with_ledger"] for r in blocked),
                   recovered=len(recovered), still_blocked=len(blocked)-len(recovered),
                   recovered_hands=len({(r["session"],r["hand"]) for r in recovered}),
                   recovered_hero=Counter(r["owners"][r["hero"]-1] for r in recovered),
                   adjacent_confirmed=sum(r["adjacent_audit_only"]["confirmed"] for r in recovered),
                   original_B_retained=sum(r["eligible"] for r in rows if r["original_level"]=="B"),
                   eligible=sum(r["eligible"] for r in rows),
                   prior_hero_reads=len(prior),
                   prior_hero_confirmed=sum(r["prior_audit_only"]["hero_confirmed"] for r in prior),
                   historical_only=[[r["session"],r["frame"]] for r in historical_only],
                   retained_v100_plus_new=len(rows)-len(blocked)+len(recovered),
                   v47_counter_blank=sum(r["v47"]["remaining"] is None for r in rows),
                   counter_matches=Counter({k:sum(r[k]["counter_match"] for r in rows) for k in ("v47","v100")}),
                   badge_conflicts={k:sum(bool(r[k]["conflicts"]) for r in rows) for k in ("v47","v100")})
    return dict(version=101, reference="windows100.json", reference_sha256=sha256(blob).hexdigest(),
                video_sha256={label:info[1][0]["source_sha256"] for label,info in sources.items()},
                method="Independent last-frame decode plus verified prior ledger. Adjacent images only validate.",
                scope="eligible is the cold single-frame gate. retained_v100_plus_new also preserves existing B records.",
                seat_order=list(SEATS), summary=summary, runs=rows)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root",type=Path)
    report = run(parser.parse_args().root.resolve())
    (REPORTS/"video101.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,
                                          separators=(",",":"))+"\n",encoding="utf8")
    print(json.dumps(report["summary"],ensure_ascii=False))
