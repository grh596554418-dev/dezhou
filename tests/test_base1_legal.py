import itertools
import unittest
from types import SimpleNamespace as NS
from poker_ai_pro.seat_rules import after, blind_seats, positions_by_seat, reopened, raise_increment
from poker_ai_pro.history.reviewed import verified_actions
from poker_ai_pro.history.action_profiles import positions
from poker_ai_pro.replay_actions import observed_route
from poker_ai_pro.g54.p1_rules import derive_limits
from poker_ai_pro.g54.p1_engine import LegalActionEngine, Rejected
from poker_ai_pro.g54.poker_math.ledger import Action, build_ledger


def bound(order,hero,actions,stacks=None,street="preflop"):
    btn=order[0]
    sb,bb=(order if len(order)==2 else order[1:3])
    starts=stacks or dict.fromkeys(order,100)
    ledger=build_ledger(starts,sb,bb,actions)
    chips=starts.copy()
    totals=[0]*9
    for e in ledger.entries:
        delta=-e.amount if e.kind=="refund" else e.amount
        chips[e.seat]-=delta
        if e.street==street and e.kind!="ante":
            totals[e.seat-1]+=delta
    profile=dict(status="VERIFIED",source="test",variant="NLHE_3_6_3_CUMULATIVE",
                 short_open_rule="FULL_INCREMENT",fold_without_wager=True,clockwise_dealt_seats=order)
    return NS(state=NS(street=street,dealer=btn),hero_seat=hero,ledger=ledger,
              snapshot=NS(starting_stacks=starts,remaining=chips,active=ledger.active,street_contributions=totals),
              provenance=dict(small_blind=sb,big_blind=bb,blinds=[3,6],legal_rule_profile=profile))


def wager(s,n):
    return Action("preflop",s,"wager",n,"incremental")


class Legal(unittest.TestCase):
    def test_all_dealt_subsets_and_buttons(self):
        count=0
        for n in range(2,10):
            for dealt in itertools.combinations(range(1,10),n):
                for btn in dealt:
                    expected=sorted(dealt,key=lambda s:(btn-s)%9 or 9)
                    self.assertEqual(after(btn,dealt),expected)
                    sb,bb=blind_seats(btn,dealt)
                    self.assertEqual((sb,bb),(btn,expected[0]) if n==2 else tuple(expected[:2]))
                    rows=[dict(seat=i,ordinal=i) for i in dealt]
                    self.assertEqual(positions(rows,btn),positions_by_seat(btn,dealt,heads_up_button="BTN/SB"))
                    count+=1
        self.assertEqual(count,2295)

    def test_heads_up_street_inversion(self):
        self.assertEqual(positions_by_seat(1,[1,3,7],ring=[1,3,7]),{1:"BTN",3:"SB",7:"BB"})
        b=bound([1,7],1,[])
        self.assertEqual(derive_limits(b).minimum_target,12)
        b=bound([1,7],7,[wager(1,3),Action("preflop",7,"check")],street="flop")
        self.assertIn("BET",derive_limits(b).allowed)
        b.hero_seat=1
        with self.assertRaises(Rejected):derive_limits(b)

    def test_observed_blinds_skip_empty(self):
        for dealt,sb,bb in (([1,7],1,7),([1,3,7],7,3)):
            bets=[0]*9
            bets[sb-1],bets[bb-1]=3,6
            row=dict(street="preflop",frame=0,contributions=bets,action_labels=[None]*9)
            events=observed_route([row],1,dealt=dealt)["actions"]
            self.assertEqual([e["seat"] for e in events],[sb,bb])

    def test_cumulative_short_raises(self):
        # Preflop UTG to 20, BTN all-in to 26, SB all-in to 33/34, BB calls.
        for target in [33,34]:
            b=bound([1,2,3,4],4,[wager(4,20),wager(1,26),wager(2,target-3),wager(3,target-6)],
                    {1:29,2:target+3,3:100,4:100})
            limits=derive_limits(b)
            self.assertEqual("RAISE" in limits.allowed,target==34)
            self.assertEqual("ALL_IN" in limits.allowed,target==34)
            self.assertEqual(limits.minimum_target,target+14)
            legal=LegalActionEngine()
            for a in legal.generate(b,limits):
                for x in (a["min_amount"],a["max_amount"]): legal.validate(a,x)
                for x in (a["min_amount"]-1,a["max_amount"]+1,True):
                    with self.assertRaises(Rejected):legal.validate(a,x)

    def test_can_only_call_all_in(self):
        b=bound([1,2],1,[],{1:8,2:100})
        self.assertEqual(derive_limits(b).allowed,("FOLD","CALL","ALL_IN"))
        self.assertNotIn("RAISE",derive_limits(bound([1,2],1,[],{1:100,2:9})).allowed)

    def test_out_of_turn_and_short_nonjam(self):
        for actions in [[wager(2,3)],[wager(1,8)]]:
            with self.assertRaises(Rejected):derive_limits(bound([1,2,3],2,actions))
        with self.assertRaises(Rejected):derive_limits(bound([1,2],2,[],street="flop"))

    def test_reviewed_hu(self):
        h=dict(button=1,undealt=[2,3,4,5,6,8,9],board=[],streets=["1b3 7b6 1f"],
               winner=7,payout=12,net=6,pot=12,refund=3)
        self.assertEqual(verified_actions(h)[1],[(7,3)])
        for line in ["7b3 1b6 7f","1b3 7b6 1f1","1b3 7b6 1r9 7f","1f"]:
            with self.assertRaises(ValueError):verified_actions(dict(h,streets=[line]))

    def test_raise_thresholds(self):
        for step in range(1,31):
            for delta in range(1,61):
                self.assertEqual(reopened(1,{1:25},25+delta,step),delta>=step)
                self.assertEqual(raise_increment(25,25+delta,step,25+delta),max(step,delta))
                if delta<step:
                    with self.assertRaises(ValueError):raise_increment(25,25+delta,step,200)
