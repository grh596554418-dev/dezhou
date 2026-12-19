"""Offline request inventory, never a verified strategy package."""
import json
from collections import Counter
from pathlib import Path
from .g54.strategy.sqlite_lookup import digest, encode


def prepare(files):
    stats=Counter()
    tasks={}
    for f in files:
        with f.open(encoding="utf8") as stream:
            for row in map(json.loads,stream):
                if row["ledger_status"]!="READY" or not row["legal_actions"]:
                    continue
                snap=row["input_snapshot"]
                r,s=snap["replay"],snap["state"]
                if s["street"]!="preflop" or r["game"]!="classic-squid" or r["blinds"]!=[3,6]:
                    continue
                if set(r["stacks"])!=set("123456789"):
                    continue
                stats["nine_preflop_frames"]+=1
                owners=s.get("squid_owners") or []
                observed=s["squid_remaining"]
                if len(owners)!=9 or set(owners)-{"present","absent"}:
                    stats["ownership_unknown"]+=1
                    continue
                derived=8-owners.count("present")
                status="conflict" if derived<1 or observed not in (None,derived) else (
                    "hypothesis_only" if observed is None else "observed_consistent")
                stats[status]+=1
                key={k:r[k] for k in ("game","blinds","ante","rake_rate_bps","rake_cap","hero_seat",
                        "position","small_blind","big_blind","legal_rule_profile","actions","observed_squid")}
                key.update(starting_stacks=r["stacks"],dealer=s["dealer"],pot=s["pot"],
                           legal=row["legal_actions"],street="preflop",remaining_stacks=s["stacks"],
                           contributions=s["contributions"])
                token=digest(encode(key))
                task=tasks.setdefault(token,dict(id=token,decision=key,remaining_if_nine_fixed=derived,
                            status=status,frames=[],formal=False))
                task["frames"].append(dict(session=f.parent.name,frame=r["frame"],source_sha256=r["source_sha256"],
                                           hand=s["hand_id"]))
    return dict(kind="RESEARCH_REQUESTS_ONLY",frames=stats,
                unique=dict(Counter(x["status"] for x in tasks.values())),
                missing=["independent rule confirmation","solver export","conditional ranges","settlement and EV trees"],
                requests=[x for x in tasks.values() if x["status"]!="conflict"],
                quarantined=[x for x in tasks.values() if x["status"]=="conflict"])


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("reports",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    files=sorted(args.reports.glob("*v47_final_?/panel.p2g54.jsonl"))
    if len(files)!=2:
        p.error("Expected two v47 replay sessions")
    result=prepare(files)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(result["frames"],result["unique"])
