"""Compare two aligned coverage200 JSONL runs without altering their opportunity set.

A=formal, B=robust. For each first A/B decision, displayed_ns (or widgets_ns)
must be its measured display timestamp on the same clock as capture_ns.
elapsed_ms alone is never a display measurement. Supply reason_code squid,
continuity or other on blocked windows. No advice means no coverage credit.
"""
import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path

from . import coverage200


GRADE = {"formal":"A", "robust":"B", "simulation":"simulation", "hint":"hint", "unknown":"unknown"}
ALIGN = ("source", "frame", "capture_ns", "hero_to_act", "hand_id", "street")
REASONS = {"squid", "continuity", "other"}


def _validate(rows):
    for i,r in enumerate(rows,1):
        if not isinstance(r,dict) or any(k not in r for k in ALIGN[:4]):
            raise ValueError(f"Missing frame identity or action control at row {i}")
        if type(r["hero_to_act"]) not in (bool,type(None)):
            raise ValueError(f"Invalid hero_to_act at row {i}")
        if r.get("reason_code") is not None and r["reason_code"] not in REASONS:
            raise ValueError(f"Invalid reason_code at row {i}")
        if any(r.get(k) is not None and not isinstance(r[k],str) for k in ("hand_id","street")):
            raise ValueError(f"Invalid hand or street at row {i}")
    return coverage200.report(rows)["windows"]


def _metric(value, target, minimum=False):
    gap = None if value is None else max(0, target-value if minimum else value-target)
    return dict(value=value,target=target,comparison=">=" if minimum else "<=",
                gap=gap,verified=value is not None,passed=gap==0)


def _summarize(records, windows):
    index={(r["source"],r["frame"]):r for r in records}
    counts=Counter(GRADE[w["kind"]] for w in windows)
    missing_codes = 0
    blocked = Counter()
    delays = []
    ab_hands = set()
    for w in windows:
        source=w["source"]
        active=[index[source,i] for i in range(w["first_frame"],w["last_frame"]+1)]
        if GRADE[w["kind"]] in ("A","B"):
            ab_hands.add((source,w["hand_id"]))
            first=next(r for r in active if coverage200._kind(r) in ("formal","robust"))
            stamp=first.get("displayed_ns",first.get("widgets_ns"))
            if stamp is not None:
                if type(stamp) is not int or stamp < first["capture_ns"]:
                    raise ValueError(f"Invalid display timestamp at {source}/{first['frame']}")
                delays.append(stamp-w["start_ns"])
        else:
            # One window can contain more than one diagnosed obstruction.
            codes={r["reason_code"] for r in active if r.get("reason_code") in REASONS}
            missing_codes += not codes
            blocked.update(codes)

    n=len(windows)
    a,ab=counts["A"],counts["A"]+counts["B"]
    def rate(v):
        return v/n if n else None
    p95=sorted(delays)[ceil(.95*len(delays))-1]/1e6 if delays else None
    metrics=dict(
        ab_coverage=_metric(rate(ab),.85,True),
        a_coverage=_metric(rate(a),.70,True),
        squid_block_rate=_metric(rate(blocked["squid"]) if not missing_codes else None,.08),
        continuity_block_rate=_metric(rate(blocked["continuity"]) if not missing_codes else None,.05),
        display_p95_ms=_metric(p95 if len(delays)==ab else None,3000))
    observed={(r["source"],r["hand_id"]) for r in records if r.get("hand_id")}
    hands={(w["source"],w["hand_id"]) for w in windows if w["hand_id"]}
    return dict(frames=len(records),windows=n,active_frames=sum(w["frames"] for w in windows),
                counts={grade:counts[grade] for grade in GRADE.values()},
                observed_hands=len(observed),action_hands=len(hands),ab_hands=len(ab_hands),
                hands_without_ab=len(hands-ab_hands),unknown_hand_windows=sum(not w["hand_id"] for w in windows),
                ab_windows=ab,reference_coverage=rate(ab+counts["simulation"]),
                blocked={code:blocked[code] for code in sorted(REASONS)},
                unclassified_windows=missing_codes,display_samples=len(delays),
                display_missing=ab-len(delays),observed_p95_ms=p95,metrics=metrics,
                targets_met=all(m["passed"] for m in metrics.values()))


def _losses(previous, current):
    lost=[]
    for old,new in zip(previous,current,strict=True):
        if old["ready"] and (not new["ready"] or
                old["kind"] in ("formal","robust") and new["kind"] not in ("formal","robust")):
            lost.append(dict(source=old["source"],first_frame=old["first_frame"],last_frame=old["last_frame"],
                             hand_id=old["hand_id"],street=old["street"],
                             before=GRADE[old["kind"]],after=GRADE[new["kind"]]))
    return lost


def compare(baseline, candidate):
    old,new=list(baseline),list(candidate)
    if len(old)!=len(new):
        raise ValueError(f"Frame count changed: {len(old)} vs {len(new)}")
    left,right=_validate(old),_validate(new)
    for i,(a,b) in enumerate(zip(old,new),1):
        mismatched=[k for k in ALIGN if a.get(k)!=b.get(k)]
        if mismatched:
            raise ValueError(f"Frame alignment mismatch at row {i}: {', '.join(mismatched)}")
    losses=_losses(left,right)
    result=dict(baseline=_summarize(old,left),candidate=_summarize(new,right),
                lost_windows=losses,by_source={})
    for source in dict.fromkeys(r["source"] for r in old):
        def select(rows):
            return [r for r in rows if r["source"]==source]
        result["by_source"][source]=dict(baseline=_summarize(select(old),select(left)),
                                          candidate=_summarize(select(new),select(right)),
                                          lost_windows=select(losses))
    result["passed"]=result["candidate"]["targets_met"] and not losses
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(argv)
    try:
        result=compare(coverage200.read_jsonl(args.baseline),coverage200.read_jsonl(args.candidate))
        code=0 if result["passed"] else 1
    except (ValueError,TypeError,KeyError,OSError) as exc:
        result=dict(passed=False,error=str(exc))
        code=2
    text=json.dumps(result,ensure_ascii=False,allow_nan=False)
    if args.output is not None:
        if args.output.resolve() in (args.baseline.resolve(),args.candidate.resolve()):
            parser.error("Output must be separate from both inputs")
        args.output.write_text(text+"\n",encoding="utf-8")
    print(text)
    return code


if __name__=="__main__":
    raise SystemExit(main())
