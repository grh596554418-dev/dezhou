"""Preflop matching caps are public information, folded stacks are not playable."""

from collections import Counter
from itertools import combinations
from math import exp, log1p
from unittest import TestCase

from poker_ai_pro import prebase73
from poker_ai_pro.base73 import run
from poker_ai_pro.g54_offline_tree import betting_round
from poker_ai_pro.g54.poker_math.settlement import layer_pots
from poker_ai_pro.pf_ranges import DECK, hand_class, strength
from poker_ai_pro.verify81 import verify
from tests.spots55 import _build


def defend(hand,behind):
    return prebase73.prior(hand, position="BB",due=54,call=60,minimum=None,
                           active=2,callers=0,raises=1,facing=(54,15,1),
                           total=72,stack=behind,last=True,bb=6,all_in=True,matchable=54)


def independent(hand):
    # A fixed 3/6 spot. The button has posted 3, the BB 6, both antes are 3.
    # The shove to 60 leaves the BB 54 to add. Both hands can invest 60.
    # Reproduce the existing heuristic at that *matched* price without
    # calling the rollout's probabilities, pressure or stack-cap helpers.
    if hand[0][0] == hand[1][0] == "A":
        return 1.
    threshold = .21+.65*(54/126)+.16+.023+.025*2+.065*log1p(9)-.035
    return 1/(1+exp((min(.84,threshold)-strength(hand,10))/.082))


def jam(cards, stack, *, unit=3):
    record = _build("cap",2,1,"preflop",{}, {1:63,2:stack})
    if unit==2:
        from coverage73 import small
        small(record)
    record["input_snapshot"]["state"]["hero_cards"] = list(cards)
    result = run(record,refine=False,samples=160,seed=31)
    row = next(row for row in result["actions"] if row["action"]=="ALL_IN")
    return record, result, row


class Preflop98(TestCase):
    def test_physical_combinations_match_independent_price_and_card_removal(self):
        for hero, aces in ((("7h","2c"),6),(("Ah","Qh"),3),(("As","Ac"),1)):
            classes = Counter()
            for hand in combinations([c for c in DECK if c not in hero],2):
                classes[hand_class(hand)] += 1
                regime,mass,target = defend(hand,1194)
                self.assertEqual((regime,mass,target),defend(hand,54))
                self.assertAlmostEqual(mass[1], independent(hand),places=13)
                self.assertAlmostEqual(mass[0]+mass[1],1.)
                self.assertEqual((mass[2],target),(0.,None))
            self.assertEqual((sum(classes.values()),len(classes),classes["AA"]),(1225,169,aces))

    def test_overhang_changes_neither_real_jam_response_nor_policy_payoff(self):
        for cards,unit in [(("7h","2c"),3),(("As","Ac"),2)]:
            left, right = [jam(cards,n,unit=unit) for n in (63,1203)]
            for record, q, row in (left,right):
                self.assertEqual(q["baseline"]["plan"]["position"],"BTN/SB")
                self.assertEqual(row["target"],20*unit)
                self.assertEqual(verify(q,snapshot=record["input_snapshot"])["status"],"verified")
            self.assertEqual(left[1]["all_in_branches"],right[1]["all_in_branches"])
            self.assertEqual(left[1]["baseline"]["payoff"][-1],right[1]["baseline"]["payoff"][-1])
            self.assertEqual(left[2]["total_ev"],right[2]["total_ev"])
            self.assertEqual(right[2]["trace"]["effective_stack_responses98"],160)

    def test_folded_stack_does_not_set_depth_but_a_live_caller_can(self):
        def evaluate(second):
            actions = [(1,60),(2,second)]
            r = _build("third",3,3,"preflop",dict(preflop=actions),{1:63,2:1203,3:903})
            return run(r,refine=False,samples=5)
        folded = evaluate(None)
        caller = evaluate(60)
        left, right = (q["baseline"]["plan"] for q in (folded,caller))
        self.assertEqual((left["matchable"],right["matchable"]),(54,894))
        self.assertEqual((left["effective_depth_bb"],right["effective_depth_bb"]),(10,150))
        self.assertFalse(left["targets"])
        self.assertTrue(right["targets"])
        self.assertEqual(folded["ranges"][1]["route"],caller["ranges"][1]["route"])
        self.assertEqual(caller["ranges"][2]["route"][0]["preflop"]["matchable"],897)

    def test_keep_minimum_raise_above_the_only_matchable_side_pot(self):
        r = _build("side",3,2,"preflop",dict(preflop=[(1,60)]),{1:63,2:1203,3:68})
        q = run(r,refine=False,samples=8)
        plan = q["baseline"]["plan"]
        self.assertEqual((plan["position"],plan["matchable"],plan["targets"]),("SB",62,[114]))
        self.assertGreater(plan["mass"]["raise"],0)
        self.assertIn(("ALL_IN",1200),[(row["action"],row["target"]) for row in q["actions"]])
        initial = dict(order=(2,3,1),active={1,2,3},pending={2,3},remaining={1:0,2:1197,3:59},
                       committed={1:60,2:3,3:6},acted={1:60},high=60,last_full=54,
                       raises=1,callers=0,facing=(54,9,1))
        def call(seat,due,target,minimum,active,callers,raises,facing,total,stacks):
            self.assertEqual((seat,due,target,minimum,facing[0],total),(3,59,65,None,5,131))
            return "CALL",target
        active,paid,_,_,refund = betting_round(initial,initial["committed"],("RAISE",114),call)
        self.assertEqual((paid,refund),({1:60,2:65,3:65},49))
        pots = layer_pots(dict.fromkeys(active,3),paid,active,merge=True)
        self.assertEqual([p.gross for p in pots],[189,10])
        self.assertEqual(pots[1].eligible,(2,3))

    def test_impossible_effective_price_rejected(self):
        with self.assertRaises(ValueError):
            defend(("As","Qh"),53)
