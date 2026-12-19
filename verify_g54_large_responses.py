"""Chronological, source-independent validation of the sequential large-raise response model."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

from verify_g54_baseline import GAME, END_CUTOFF, HELD_SOURCES, TRAIN_CUTOFF
from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.g54_preflop_approx import Assumptions, BLIND_WEIGHT, LIMP_WEIGHT, category, response_probability
from poker_ai_pro.history.raise_responses import (
    ACTIONS, counts, first_large_mix, first_large_rows, response_levels, response_mix, scan, shrunk_response,
)

TIERS = Counter(category(cards) for cards in combinations(DECK,2))


def hands(rows):
    result = {}
    for row in rows:
        result.setdefault(row["hand_id"], []).append(row)
    return list(result.values())


def distribution(rows):
    outcomes = Counter()
    for hand in hands(rows):
        calls = sum(r["action"]=="call" for r in hand)
        raised = any(r["action"]=="raise" for r in hand)
        outcomes[f"{min(calls,2)}:{int(raised)}"] += 1
    return dict(hands=sum(outcomes.values()),joint=dict(outcomes),
                callers={i:sum(outcomes[f"{i}:{r}"] for r in (0,1)) for i in range(3)},
                reraised=sum(outcomes[f"{i}:1"] for i in range(3)))


def rates(seat, target, active, callers, original_field, training, large, model):
    weights = LIMP_WEIGHT if seat["limped"] else BLIND_WEIGHT
    mass = sum(TIERS[tier]*weights[tier] for tier in TIERS)
    base = [0.,0.,0.]
    for tier in TIERS:
        portion = TIERS[tier]*weights[tier]/mass
        raise_rate = (0.,0.,.025,.12)[tier] if target<135 else 0.
        call = (1-raise_rate)*response_probability("RAISE",target,target-seat["faced"],tier,
                                                    seat["seat"],Assumptions("baseline"),0.)
        for index,value in enumerate((1-call-raise_rate,call,raise_rate)):
            base[index] += portion*value
    if model=="sequential":
        mix, trace = first_large_mix(large,position=seat["position"],initial_active=original_field,callers=callers)
    else:
        group,_,trace = response_levels(training,kind="first",active=active,position=seat["position"],
                                        prior=bool(callers),size=">pot",depth=None,player=None)
        mix = response_mix(group,cap=.25 if trace["chosen_group"]=="same_format" else .40)
    fold,call,reraise = shrunk_response(base,mix)
    return ((fold,call,reraise) if target<135 else (fold,call+reraise,0.)),trace


def forecast(hand, training, large, model, *, predictor=rates):
    opening = hand[0]
    order = opening["response_order"]
    target = opening["raise_to"]

    @lru_cache(maxsize=None)
    def visit(index, active, callers):
        if index==len(order):
            return {f"{callers}:0":1.}
        (fold,call,raise_rate),_ = predictor(order[index],target,active,callers,opening["raise_active"],training,large,model)
        result = Counter({f"{callers}:1":raise_rate})
        for weight,next_active,next_callers in ((fold,active-1,callers),(call,active,min(2,callers+1))):
            for key,probability in visit(index+1,next_active,next_callers).items():
                result[key] += weight*probability
        return result

    return dict(visit(0,opening["raise_active"],0))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",type=Path,default=Path("poker_ai_pro_history.sqlite"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    train=list(scan(args.history,GAME,TRAIN_CUTOFF,""))
    large=first_large_rows(train)
    test=[r for r in first_large_rows(scan(args.history,GAME,END_CUTOFF,"")) if r["source_sha256"] in HELD_SOURCES]
    assert not {r["source_sha256"] for r in train}.intersection(r["source_sha256"] for r in test)
    assert not {r["hand_id"] for r in train}.intersection(r["hand_id"] for r in test)
    assert max(r["as_of_julian"] for r in train)<min(r["as_of_julian"] for r in test)
    models=("legacy","sequential")
    per_hand=[dict(hand_id=hand[0]["hand_id"],observed=distribution(hand),
                   **{m:forecast(hand,train,large,m) for m in models}) for hand in hands(test)]
    per_action=[]
    for row in test:
        per_action.append(dict(row, **{m:rates(row,row["raise_to"],row["active"],row["prior_call_count"],
                                              row["raise_active"],train,large,m) for m in models}))
    diagnostics={}
    for model in models:
        marginals=[sum(row[model][0][i] for row in per_action)/len(test) for i in range(3)]
        joint={f"{i}:{r}":sum(row[model].get(f"{i}:{r}",0) for row in per_hand)/len(per_hand)
               for i in range(3) for r in (0,1)}
        diagnostics[model]=dict(seat=marginals, joint=joint,
            callers={i:joint[f"{i}:0"]+joint[f"{i}:1"] for i in range(3)},
            reraised=sum(joint[f"{i}:1"] for i in range(3)),
            seat_brier=sum(sum((prob-(i==("fold","call","raise").index(row["action"])))**2
                               for i,prob in enumerate(row[model][0])) for row in per_action)/len(test),
            hand_brier=sum(sum((row[model].get(key,0)-(key in row["observed"]["joint"]))**2
                               for key in joint) for row in per_hand)/len(per_hand))
    def grouped(rows):
        return {str(n):dict(overall=counts(r for r in rows if min(r["prior_call_count"],2)==n),
            by_seat={str(seat):counts(r for r in rows if min(r["prior_call_count"],2)==n and r["seat"]==seat)
                     for seat in sorted({r["seat"] for r in rows})}) for n in range(3)}
    result=dict(calibration_cutoff=TRAIN_CUTOFF, holdout_sources=sorted(HELD_SOURCES),
                training=dict(seats=grouped(large),hands=distribution(large)),
                holdout=dict(seats=grouped(test),hands=distribution(test)),
                scores=diagnostics, hand_forecasts=per_hand, seat_forecasts=per_action)
    with args.out.open("x",encoding="utf-8") as dst:
        json.dump(result,dst,indent=2)
    print(result["training"]["hands"],result["holdout"]["hands"],diagnostics)


if __name__=="__main__":
    main()
