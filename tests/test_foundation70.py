from unittest import TestCase
from math import isfinite
from tests.spots55 import table
from poker_ai_pro.g54_offline_tree import evaluate
from poker_ai_pro.g54.poker_math.squid_round import SquidRound,round_value
from poker_ai_pro.g54.poker_math.settlement import layer_pots,simulation_rules,take_rake,pot_winners
from poker_ai_pro.offline_review.unified69 import ranked

class FoundationTest(TestCase):
    def test_all_seat_counts_and_streets(self):
        for n in range(2,10):
            for street in ('preflop','flop','turn','river'):
                with self.subTest(players=n,street=street):
                    q=evaluate(table(n,street),samples=16,seed=70)
                    self.assertTrue(q['actions'])
                    self.assertEqual(q['street'],street)
                    for a in q['actions']:
                        self.assertTrue(isfinite(a['total_ev']))
                        self.assertEqual(a['total_ev'],a['chip_ev'])
                        if a['action']=='FOLD':self.assertEqual(a['total_ev'],0)
                    self.assertEqual(sum(b['count'] for b in q['all_in_branches'].values()),16)

    def test_main_and_side_award_do_not_mix(self):
        pots=layer_pots(dict.fromkeys(range(1,10),3),{1:10,2:100,3:100},[1,2,3],merge=True)
        self.assertEqual([p.gross for p in pots],[57,180])
        ranks={1:9,2:7,3:6}
        state=SquidRound(frozenset(range(3,10)),6)
        main=pot_winners(pots[0],ranks)
        self.assertEqual(state.award_for_pot(set(main)),1)
        self.assertEqual(set(pot_winners(pots[1],ranks)),{2})
        self.assertEqual(round_value(state.holders,pots[0].eligible,ranks,2),-288)
        self.assertIsNone(state.award_for_pot({1,2}))
        self.assertIsNone(state.award_for_pot({3}))
        self.assertEqual(sum(state.after_hand(1).transfers.values()),0)

    def test_rake_scenario_only(self):
        rules=simulation_rules()
        for bb in (4,6):
            pots=layer_pots({},dict.fromkeys([1,2],500),[1,2],merge=True)
            self.assertEqual(take_rake(pots,[],rules,[],big_blind=bb)[0],0)
            total,fees=take_rake(pots,['Ad','4s','Tc'],rules,[],big_blind=bb)
            self.assertEqual(total,3*bb)
            self.assertEqual(sum(fees),total)

    def test_free_check_tie_does_not_override_genuine_ev(self):
        rows=[dict(action=a,target=0,total_ev=0.) for a in ("FOLD","CHECK")]
        self.assertEqual(ranked(dict(actions=rows))[1][0]["action"],"CHECK")
        rows[0]["total_ev"]=.001
        self.assertEqual(ranked(dict(actions=rows))[1][0]["action"],"FOLD")

    def test_hero_reraise_uses_own_cards(self):
        from unittest.mock import patch
        from poker_ai_pro.preprior70 import prior
        r=table(6,"preflop")
        r["input_snapshot"]["state"]["hero_cards"]=["Ac","Ad"]
        calls=[]
        def probe(hand,**kw):
            if set(hand)=={"Ac","Ad"}:calls.append(kw["raises"])
            return prior(hand,**kw)
        with patch("poker_ai_pro.preprior70.prior",probe):
            result=evaluate(r,samples=64)
        self.assertTrue(calls)
        self.assertEqual(result["response_model"],"contextual_v70")
        self.assertTrue(all(n>=1 for n in calls))

    def test_hidden_action_can_overlap_top(self):
        from poker_ai_pro.offline_review.unified69 import estimate
        data=dict(actions=[dict(action="BET",target=n,total_ev=10-n,mc95=.1) for n in range(1,5)])
        self.assertFalse(estimate(data,str)["sampling_overlap"])
        data["actions"][-1]["mc95"]=5.
        result=estimate(data,str)
        self.assertTrue(result["sampling_overlap"])
        self.assertEqual(len(result["actions"]),3)
