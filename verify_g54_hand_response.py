"""Expanded holdout and seat/whole-hand error diagnosis; never activates a model."""
import argparse
from collections import Counter
from contextlib import closing
from itertools import product
import json
from pathlib import Path

from verify_g54_followup import bins, build_reviewed_holdout, category_scores, write
from verify_g54_large_responses import distribution, forecast, hands, rates
from verify_g54_model_update import score
from poker_ai_pro.history import store
from poker_ai_pro.history.response_models import BOOTSTRAP, CANDIDATE, GATE, read

A = "20261204_184901_a7c84949"
B = "20261205_200123_24d9662e"
MORE = [
 dict(session=A,pending_id=73,frames=[8,11,14,17,23,26,29,40,64,72,84],button=2,
      board=["Qd","Kh","2h","7h","4d"],flop_allin=6,showdown=True,
      streets=["1b3 9b6 8r48 7r207 6c207 5f 4f 3f 2f 1c204 9f 8c159",
               "1x 8x 7t861 6r927 1f 8f 7c66"],winner=6,pot=2715,payout=2697,refund=0,net=1560,
      opening_pot=36,raise_to=48,completed_frame=64,initial=[1191,2406,2741,4049,1668,1137,3650,1233,1806]),
 dict(session=A,pending_id=76,frames=[321,324,331,336,342,347,351,354,357,360,363,366],button=8,board=[],
      streets=["7b3 6b6 5f 4f 3c6 2c6 1c6 9c6 8c6 7r168 6f 3f 2f 1f 9f 8f"],
      winner=7,pot=69,payout=67,refund=162,net=58,opening_pot=66,raise_to=168,completed_frame=366,
      initial=[2292,2391,1191,3779,1398,2691,3630,1065,1996]),
 dict(session=A,pending_id=78,frames=[490,494,499,504,509,514,519,524,528,532,535],button=6,
      board=["Ts","Th","Qh"],streets=["5b3 4b6 3f 2c6 1f 9f 8r54 7c54 6f 5f 4f 2c48","2x 8t99 7f 2f"],
      winner=8,pot=198,payout=193,refund=99,net=136,opening_pot=42,raise_to=54,completed_frame=535,
      initial=[1902,2379,1179,4178,1386,2673,3679,1653,1984]),
 dict(session=A,pending_id=85,frames=[1064,1070,1078,1084,1090,1096,1102,1110,1120,1140,1171],button=9,
      board=["Ks","3s","3h","Kh"],
      streets=["8b3 7b6 6c6 5f 4f 3f 2f 1c6 9c6 8c3 7r102 6f 1c96 9f 8c96",
               "8x 7x 1x","8t171 7f 1f"],
      winner=8,pot=345,payout=335,refund=171,net=230,opening_pot=57,raise_to=102,completed_frame=1171,
      initial=[2277,2118,1432,3920,2991,2532,3472,1747,1741]),
 dict(session=B,pending_id=95,frames=[60,66,72,77,83,87,91,96,103,112,128,134],button=1,
      board=["7c","7h","Qd","Jc"],
      streets=["9b3 8b6 7c6 6f 5f 4r54 3f 2f 1f 9c51 8f 7c48","9x 7x 4x","9x 7x 4t132 9f 7f"],
      winner=4,pot=195,payout=190,refund=132,net=133,opening_pot=42,raise_to=54,completed_frame=134,
      initial=[502,3068,567,3949,1917,1844,4009,2673,2767]),
 dict(session=B,pending_id=96,frames=[145,150,157,160,164,169,178,190,208,224,266],button=9,
      board=["Th","Ad","Tc","6c","7s"],
      streets=["8b3 7b6 6r57 5c57 4c57 3f 2f 1f 9f 8f 7f",
               "6t72 5c72 4c72","6x 5x 4x","6x 5x 4t507 6f 5f"],
      winner=4,pot=423,payout=411,refund=507,net=279,opening_pot=36,raise_to=57,completed_frame=266,
      initial=[499,3065,564,4082,1914,1841,3952,2664,2710]),
 dict(session=B,pending_id=97,frames=[274,280,288,291,294,299,304,310,322,345,350,357],button=8,
      board=["Kh","Jc","2s","7d","6c"],
      streets=["7b3 6b6 5c6 4r54 3f 2f 1f 9c54 8f 7c51 6c48 5f",*["7x 6x 4x 9x"]*3],
      winner=9,pot=249,payout=242,refund=0,net=185,showdown=True,opening_pot=42,raise_to=54,completed_frame=350,
      initial=[496,3062,1161,4361,1782,1709,3943,2658,2707]),
 dict(session=B,pending_id=106,frames=[1028,1034,1040,1046,1050,1056,1062,1070,1080],button=8,
      undealt=[1],board=["Ts","Jc","5d"],
      streets=["7b3 6b6 5f 4f 3c6 2f 9r60 8f 7c57 6f 3f","7x 9t156 7f"],
      winner=9,pot=156,payout=152,refund=156,net=89,opening_pot=39,raise_to=60,completed_frame=1080,
      initial=[None,3195,1416,4635,1449,2433,3877,3434,4930]),
]
KEYS = tuple(f"{n}:{r}" for n,r in product(range(3),range(2)))
ACTIONS = ("fold","call","raise")


def average(values):
    return sum(values)/len(values)



def attribution(old,new,held):
    rows=[]
    for call_rows,raise_rows in ((old,old),(new,old),(old,new),(new,new)):
        def combined(seat, target, active, callers, field, *_):
            (fold,call,_),_=rates(seat,target,active,callers,field,call_rows,call_rows,"sequential")
            (_,_,reraise),_=rates(seat,target,active,callers,field,raise_rows,raise_rows,"sequential")
            continue_call = call/(fold+call)
            return ((1-reraise)*(1-continue_call),(1-reraise)*continue_call,reraise),None
        dist=[forecast(hand,[],[],"sequential",predictor=combined) for hand in hands(held)]
        joint={k:average([x.get(k,0) for x in dist]) for k in KEYS}
        rows.append(dict(call_model="old" if call_rows is old else "candidate",
                         reraise_model="old" if raise_rows is old else "candidate",
                         joint=joint,multiple_callers=joint["2:0"]+joint["2:1"]))
    return rows

def trace(old,new,holdout):
    seat_rows=[]
    hand_rows=[]
    hist=distribution(new)
    empirical={key:hist["joint"].get(key,0)/hist["hands"] for key in KEYS}
    raw_counts=[Counter(r["action"] for r in new if min(r["prior_call_count"],2)==n) for n in range(3)]
    marginal=Counter(r["action"] for r in new)
    for hand in hands(holdout):
        local=[]
        for row in hand:
            n=min(2,row["prior_call_count"])
            bucket=raw_counts[n] if sum(raw_counts[n].values())>=12 else marginal
            flat=[bucket[x]/sum(bucket.values()) for x in ACTIONS]
            def predict(rows):
                return rates(row,row["raise_to"],row["active"],row["prior_call_count"],
                             row["raise_active"],rows,rows,"sequential")[0]
            local.append(dict(row,old=predict(old),candidate=predict(new),empirical_seat=flat))
        seat_rows.extend(local)
        hand_rows.append(dict(hand_id=hand[0]["hand_id"],source=hand[0]["source_sha256"],
                              observed=next(iter(distribution(hand)["joint"])),
                              old=forecast(hand,old,old,"sequential"),
                              candidate=forecast(hand,new,new,"sequential"), empirical_hand=empirical))
    score_seats={name:average([sum((p-(action==r["action"]))**2 for p,action in zip(r[name],ACTIONS))
                              for r in seat_rows]) for name in ("old","candidate","empirical_seat")}
    score_hands={name:average([sum((r[name].get(k,0)-(k==r["observed"]))**2 for k in KEYS)
                              for r in hand_rows]) for name in ("old","candidate","empirical_hand")}
    joint={name:{key:average([row[name].get(key,0) for row in hand_rows]) for key in KEYS}
           for name in ("old","candidate","empirical_hand")}
    return dict(seats=seat_rows,hands=hand_rows,attribution=attribution(old,new,holdout),single_seat_brier=score_seats,joint_brier=score_hands,joint=joint,
                category_old=category_scores(old,holdout),category_candidate=category_scores(new,holdout),
                actual=distribution(holdout))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True)
    last=Path("poker_ai_pro_reports/g54_v15_followup_final")
    with closing(store.connect(last/"history_clone.sqlite",read_only=True)) as db:
        old,=read(db,BOOTSTRAP)
        new=read(db,CANDIDATE)[-1]
    fresh=build_reviewed_holdout(out/"new_source_holdout.sqlite",out,MORE)
    assert len(hands(fresh))==len(MORE)
    assert not {r["source_sha256"] for r in fresh}.intersection(r["source_sha256"] for r in new["rows"])
    assert max(r["as_of_julian"] for r in new["rows"])<min(r["as_of_julian"] for r in fresh)
    earlier=json.loads((last/"assessment.json").read_text(encoding="utf-8"))["held_rows"]
    # Local database IDs are independent. Keep the earlier IDs in a separate namespace.
    expanded=fresh+[dict(r,hand_id=-r["hand_id"]) for r in earlier]
    d={name:trace(old["rows"],new["rows"],rows)
       for name,rows in (("original_v15",earlier),("fresh_sources_only",fresh),("expanded_diagnostic",expanded))}
    write(out/"diagnosis.json",dict(gate=GATE,enabled=False,training=bins(new["rows"]),fresh=bins(fresh),
        expanded=bins(expanded),clips=MORE,comparisons=d,
        note="Earlier holdout was consumed in v15; expanded pool is diagnostic only. Fresh gate sample remains short."))


if __name__=="__main__":
    main()
