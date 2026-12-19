"""Effective prices change the policy input, never the real chip ledger."""
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import g54_offline_tree as tree
from poker_ai_pro.base73 import run
from poker_ai_pro.continuation73 import continue_streets
from poker_ai_pro.effective75 import initial_wagers
from poker_ai_pro.g54.poker_math.ledger import Action, build_ledger
from poker_ai_pro.g54.poker_math.settlement import layer_pots
from tests.spots55 import _build


class EffectivePrices(TestCase):
    def test_audit_distinguishes_release_from_baseline(self):
        from accept64 import cases
        from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
        regular = _build("audit", 3, 1, "preflop", {})
        self.assertNotIn("baseline", tree.evaluate(regular, samples=2))
        sample = run(regular, refine=False, samples=2)
        exact = run(next(cases())[1])
        regular["input_snapshot"]["replay"]["game"] = "classic-squid"
        blocked = run(regular, refine=False, samples=2)
        self.assertEqual(blocked["baseline"]["level"], "blocked")
        for result in (sample, exact, blocked):
            self.assertEqual(result["baseline"]["version"], "1.0")
            self.assertEqual(result["baseline"]["panel_version"], LIVE_PANEL_VERSION)

    def test_six_way_cover_and_jam_match_in_every_column(self):
        # B1429, renumbered clockwise. 1246 covers all five remaining opponents.
        record = _build("cover", 9, 1, "flop", dict(
            preflop=[(4,6),(5,6),(6,72),(7,None),(8,None),(9,None),
                     (1,72),(2,72),(3,72),(4,72),(5,72)],
            flop=[(2,0),(3,0),(4,0),(5,0),(6,309)]),
            {1:2288,2:1084,3:822,4:406,5:888,6:1321})
        state = record["input_snapshot"]["state"]
        state.update(hero_cards=["Td","Qc"], visible_cards=["Jd","Qh","Ad"])
        self.assertEqual(state["pot"],768)
        q = run(record, refine=False, samples=40)
        cover, jam = q["actions"][-2:]
        self.assertEqual([(r["action"],r["target"]) for r in (cover,jam)],
                         [("RAISE",1246),("ALL_IN",2213)])
        self.assertEqual(cover["example"][1:],jam["example"][1:])
        self.assertEqual(jam["trace"]["refund_chips"]-cover["trace"]["refund_chips"],967*40)
        self.assertEqual(cover["total_ev"],jam["total_ev"])
        self.assertEqual(*q["baseline"]["payoff"][-2:])

    def test_observed_raise_and_call_from_ledger(self):
        ledger = build_ledger({1:500,2:33,3:500,4:500},2,3,[
            Action("preflop",4,"wager",60,"raise_to")])
        initial = dict(order=(1,2,3,4), active={1,2,3,4}, pending={1,2,3},
                       remaining={1:497,2:27,3:491,4:437}, committed={1:0,2:3,3:6,4:60},
                       acted={4:60}, high=60, last_full=54)
        wagers = initial_wagers(ledger,"preflop",initial)
        seen = {}
        def choose(s,due,call,minimum,players,callers,raises,facing,total,stacks):
            seen[s] = due,call,minimum,callers,facing,total
            return "CALL",call
        live, paid, _, _, refund = tree.betting_round(initial,wagers,("CALL",60),choose)
        # Both face the same original raise. SB can add only 27 chips, BB can raise.
        self.assertEqual(seen[2],(27,30,None,1,(24,9,4),69))
        self.assertEqual(seen[3],(54,60,114,2,(54,9,4),156))
        self.assertEqual((live,paid,refund),({1,2,3,4},{1:60,2:30,3:60,4:60},0))
        self.assertEqual(wagers,{1:0,2:3,3:6,4:60})

    def test_reraise_entirely_above_short_seat_retains_real_side_pot(self):
        initial = dict(order=(1,2,3,4), active={1,2,3,4}, pending={1,2,3,4},
                       remaining={1:500,2:500,3:30,4:500}, committed=dict.fromkeys(range(1,5),0),
                       acted={}, high=0, last_full=6, raises=0, callers=0, facing=None)
        def play(size):
            seen = {}
            def choose(s,due,call,minimum,players,callers,raises,facing,total,stacks):
                seen[s] = due,call,minimum,facing,total
                return ("RAISE",size) if s==2 else ("CALL",call)
            paid = dict.fromkeys(initial["active"],10)
            live, final, _, _, refund = tree.betting_round(initial,paid,("BET",80),choose)
            pots = layer_pots(dict.fromkeys(live,3),final,live,merge=True)
            self.assertEqual(refund,0)
            self.assertEqual(pots[0].gross,172)
            self.assertEqual(pots[1].eligible,(1,2,4))
            return seen,pots[1].gross
        a,small = play(160)
        b,large = play(220)
        self.assertEqual(a[3],(30,30,None,(0,70,2),100))
        self.assertEqual(a[3],b[3])
        self.assertEqual(a[4],(160,160,240,(80,120,2),310))
        self.assertEqual(b[4],(220,220,360,(140,120,2),370))
        self.assertEqual(large-small,180)

    def test_all_future_streets_cap_each_response_and_keep_refund(self):
        for shown,k in ((0,3),(3,4),(4,5)):
            module = "continuation73" if k==3 else "future72"
            with self.subTest(street=k), patch("poker_ai_pro."+module+".choose",
                     side_effect=[("BET",60),("CALL",30)]) as policy:
                live,final,trace,_,refund = continue_streets({1,2,3},{1:10,2:10,3:10},
                    order=[2,3,1],capacity={1:10,2:200,3:40},positions={},
                    board=("2c","3c","4s","7d","8d"),shown=shown,
                    holes={2:("Ac","Kc"),3:("As","Ks")},ante=9,bb=6,
                    rolls={k:[.1,.2]},play=tree.betting_round)
                args = policy.call_args_list[1].args
                self.assertEqual(args[3:6],(30,30,None))
                self.assertEqual(args[9:11],((30,39,2),69))
                self.assertEqual((live,final,refund),({1,2,3},{1:10,2:40,3:40},30))
                self.assertEqual([n for n,_ in trace],[k])

    def test_history_bands_use_effective_size_on_short_blind(self):
        # 3/6/3, BTN raises. SB can reach only 12, so 6 is the effective
        # increase over the BB, no matter how much more the BTN can invest.
        record = _build("history",3,1,"preflop",{}, {2:15})
        sample = dict(raise_number="first",active=3,position="SB",prior_call=False,
                      size="<=half",depth="<=40bb",player_id=1,action="fold")
        with patch.object(tree,"history_by_id",return_value={}), patch.object(
                tree,"scan",return_value=[sample]), patch.object(tree,"bands",wraps=tree.bands) as bands:
            result = tree.evaluate(record,history_db="test",samples=2)
        self.assertTrue(result["history_responses"])
        self.assertIn((6,18,0,6),[c.args for c in bands.call_args_list])
        self.assertFalse(any(c.args[0]>6 and c.args[1]==18 and c.args[2]==0
                             for c in bands.call_args_list))
