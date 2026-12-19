"""Offline mathematical oracles and a chronological response-probability holdout."""
import argparse
from datetime import datetime
from fractions import Fraction as F
from itertools import combinations, product
import json
from math import log
from pathlib import Path

from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.g54.poker_math.ledger import Action, build_ledger
from poker_ai_pro.g54.poker_math.settlement import ExtraAccount, ScenarioRules, settle
from poker_ai_pro.g54.poker_math.squid_round import SquidRound
from poker_ai_pro.g54.poker_math.value import Branch, incremental_ev
from poker_ai_pro.g54_preflop_approx import (
    Assumptions, BLIND_WEIGHT, LIMP_WEIGHT, category, response_probability,
)
from poker_ai_pro.history.raise_responses import ACTIONS, counts, response_levels, response_mix, scan, shrunk_response

BOARD = ("2c", "5d", "8h", "Tc", "Jd")
HERO = ("Ah", "As")
# Each entry carries an independent, predeclared rank order and integer mass.
RANGES = {
    2: ((("Jh","Js"), 4, 2), (("3h","4s"), 0, 3)),
    3: ((("Th","Ts"), 3, 1), (("6h","6d"), 1, 2)),
    4: ((("4c","4d"), 1, 1),),
}
RULE = ScenarioRules("river fixture: 3%, cap 18, floor, main first",
                     "flop_seen", "eligible_contested", "floor", "main_first", "clockwise_after_button")
GAME = (3, 6, "classic_squid")
TRAIN_CUTOFF = "2026-12-02T00:07:37.100000+08:00"
END_CUTOFF = "2026-12-06T23:59:59+08:00"
HELD_SOURCES = {
    "14ad25a3e3109553597d79068690aa50c4339e33996bee210efcaaaa7a5ea50d",
    "07584ddcaedb3f1bcb553055f0c38dbf8a9733af4a6a7c085c7713019f650bd2",
}


def river_case(players, *, squid=False):
    dealt = 9 if squid else players
    opening = {seat: 99 for seat in range(1,dealt+1)}
    opening[1] = 57
    if players==4:
        opening[4] = 33
    actors = tuple(range(1,players+1))
    # Clockwise numbering descends. After the button, seat 2 acts before hero.
    button = 1 if players==2 else 3
    small, big = (1,2) if players==2 else (2,1)
    before_blinds = [Action("preflop",seat,"wager",6,"incremental") if seat in actors
                     else Action("preflop",seat,"fold") for seat in range(dealt,2,-1)]
    fixed = before_blinds + [Action("preflop",small,"wager",3,"incremental"),
                             Action("preflop",big,"check")]
    fixed += [Action(street,seat,"check") for street in ("flop","turn")
              for seat in (2,1,*reversed(actors[2:]))]
    fixed.append(Action("river",2,"wager",12,"incremental"))
    prefix = build_ledger(opening,small,big,fixed)
    rows = {}
    for target in (0,12,24,36,48):
        branches = []
        exact_cash = exact_fish = F(0)
        total_weight = 0
        branch_log = []
        for draw in product(*(RANGES[seat] for seat in actors[1:])):
            hands = {1:HERO, **{seat:item[0] for seat,item in zip(actors[1:],draw)}}
            rank = {1:2, **{seat:item[1] for seat,item in zip(actors[1:],draw)}}
            weight = 1
            for item in draw:
                weight *= item[2]
            total_weight += weight
            suffix = [Action("river",1,"wager",target,"incremental") if target else Action("river",1,"fold")]
            live = {2}
            committed = {seat:6 for seat in actors}
            committed[2] += 12
            if target:
                committed[1] += target
                live.add(1)
            for seat in reversed(actors[2:]):
                # Seat 3 calls small sizes with either holding, larger sizes with value only.
                # Seat 4 has only 24 chips behind and calls up to its stack.
                pays = min(target or 12,opening[seat]-9) if seat==4 or rank[seat]>=3 or target<=24 else 0
                if pays:
                    suffix.append(Action("river",seat,"wager",pays,"incremental"))
                    committed[seat] += pays
                    live.add(seat)
                else:
                    suffix.append(Action("river",seat,"fold"))
            if target>12:
                if rank[2]>=4:
                    suffix.append(Action("river",2,"wager",target-12,"incremental"))
                    committed[2] += target-12
                else:
                    suffix.append(Action("river",2,"fold"))
                    live.remove(2)
            # Independent oracle distributes each chip layer directly to its known winner.
            top, second = sorted(committed.values(),reverse=True)[:2]
            refund_seat = max(committed,key=committed.get)
            refund = top-second
            committed[refund_seat] -= refund
            winner = max(live,key=rank.get)
            won = {seat:0 for seat in actors}
            won[winner] += 3*dealt
            for chip in range(1,max(committed.values())+1):
                eligible = [seat for seat in live if committed[seat]>=chip]
                won[max(eligible,key=rank.get)] += sum(x>=chip for x in committed.values())
            gross = sum(committed.values())+3*dealt
            rake = min(18,3*gross//100)
            cash = won[1]-(rake if winner==1 else 0)-target+(refund if refund_seat==1 else 0)
            fish = (36 if winner==1 else -288 if winner==2 else -126) if squid else 0
            exact_cash += weight*cash
            exact_fish += weight*fish
            ledger = build_ledger(opening,small,big,fixed+suffix,closed=True)
            settled = settle(ledger,board=BOARD,holes=hands,rules=RULE,button=button,
                             extras=tuple(ExtraAccount(kind,"not_applicable","offline math fixture")
                                          for kind in ("squid","insurance","other")))
            branch = Branch(str(len(branches)),F(weight),ledger,settled,len(prefix.entries))
            branches.append(branch)
            engine_fish = 0
            if squid:
                round_state = SquidRound(frozenset(range(3,10)))
                main_winner, = settled.pots[0].winners
                if main_winner in {1,2}:
                    round_state = round_state.after_hand(main_winner)
                    engine_fish = round_state.expected_transfers()[1]
                else:
                    engine_fish = round_state.expected_transfers({1:F(1,2),2:F(1,2)})[1]
            assert engine_fish==fish
            assert incremental_ev(str(target),1,[branch]).poker_ev==cash
            branch_log.append(dict(probability_mass=weight, holes=hands, responses=[str(a) for a in suffix],
                                   main_winner=winner, gross=gross, rake=rake, refund=refund,
                                   cash=cash, squid=fish))
        action = incremental_ev(str(target),1,branches)
        assert action.poker_ev==exact_cash/total_weight and not action.unresolved
        rows[target] = dict(engine_cash=action.poker_ev, oracle_cash=exact_cash/total_weight,
                            squid=exact_fish/total_weight, branches=branch_log)
    fold = rows[0]["squid"]
    for result in rows.values():
        result["squid"] -= fold
        result["engine_net"] = result["engine_cash"]+result["squid"]
        result["oracle_net"] = result["oracle_cash"]+result["squid"]
    best = max(rows,key=lambda action:rows[action]["oracle_net"])
    return dict(dealt=dealt,river_live=players,board=BOARD,hero=HERO,start_stacks=opening,
                button=button,blinds=[small,big],river_order=(2,1,*reversed(actors[2:])),
                river_bet=12,squid=squid,best_target=best,actions=rows)


def response_holdout(db):
    training = list(scan(db,GAME,TRAIN_CUTOFF,""))
    available = list(scan(db,GAME,END_CUTOFF,""))
    assert not HELD_SOURCES.intersection(row["source_sha256"] for row in training)
    assert not {r["hand_id"] for r in training}.intersection(
        r["hand_id"] for r in available if r["source_sha256"] in HELD_SOURCES)
    holdout = [r for r in available if r["source_sha256"] in HELD_SOURCES and r["active"]>2]
    cutoff_julian = datetime.fromisoformat(TRAIN_CUTOFF).timestamp()/86400+2440587.5
    assert all(row["as_of_julian"]>cutoff_julian for row in holdout)
    deck_tiers = [category(cards) for cards in combinations(DECK,2)]
    predictions = []
    for row in holdout:
        group,_,trace = response_levels(training,kind=row["raise_number"],active=row["active"],
            position=row["position"],prior=row["prior_call"],size=row["size"],depth=row["depth"],player=None)
        mix = response_mix(group,cap=.25 if trace["chosen_group"]=="same_format" else .40)
        # Both models see the same unknown-hand prior. Assume funded re-raises;
        # historical stack depth is unknown, so this is a conditional diagnostic.
        weights = LIMP_WEIGHT if row["limped"] else BLIND_WEIGHT
        base = [0.,0.,0.]
        mass = sum(weights[tier] for tier in deck_tiers)
        for tier in range(4):
            weight = deck_tiers.count(tier)*weights[tier]/mass
            raise_rate = (0.,0.,.025,.12)[tier] if row["raise_to"]<135 else 0.
            call = (1-raise_rate)*response_probability("RAISE",row["raise_to"],
                row["raise_to"]-row["faced"],tier,row["player_id"],Assumptions("baseline"),0.)
            for i,value in enumerate((1-call-raise_rate,call,raise_rate)):
                base[i] += weight*value
        adjusted = shrunk_response(base,mix)
        if row["raise_to"]>=135:
            adjusted = (adjusted[0],adjusted[1]+adjusted[2],0.)
        outcome = "reraise" if row["action"]=="raise" else row["action"]
        predictions.append(dict(row, outcome=outcome,baseline=base,group=adjusted,
                                group_trace=trace,group_weight=mix[0]))
    segments = {}
    for kind in ("first","reraise"):
        rows = [r for r in predictions if r["raise_number"]==kind]
        if not rows:
            continue
        scores = {}
        for model in ("baseline","group"):
            scores[model] = dict(mean_probabilities=[sum(r[model][i] for r in rows)/len(rows) for i in range(3)],
                brier=sum(sum((value-(action==r["outcome"]))**2 for action,value in zip(ACTIONS,r[model]))
                          for r in rows)/len(rows),
                log_loss=-sum(log(max(1e-12,r[model][ACTIONS.index(r["outcome"])])) for r in rows)/len(rows))
        segments[kind] = dict(hands=len({r["hand_id"] for r in rows}),observed=counts(rows),scores=scores,
                              adjusted_predictions=sum(r["group_weight"]>0 for r in rows))
    return dict(time_split=TRAIN_CUTOFF, held_out_sources=sorted(HELD_SOURCES), segments=segments, rows=predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",type=Path,default=Path("poker_ai_pro_history.sqlite"))
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    cases = {str(n):river_case(n) for n in (2,3,4)}
    cases["classic_squid"] = river_case(3,squid=True)
    holdout = response_holdout(args.history)
    with args.out.open("x",encoding="utf8") as handle:
        json.dump(dict(math=cases,holdout=holdout),handle,default=str,indent=2)
    print({k:{x:str(r["engine_net"]) for x,r in v["actions"].items()} for k,v in cases.items()})
    print(holdout["segments"])


if __name__ == "__main__":
    main()
