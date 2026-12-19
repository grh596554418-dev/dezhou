"""Conditional range audit and final sampling share one causal likelihood path."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import g54_offline_tree as tree
from poker_ai_pro.base73 import run
from poker_ai_pro.g54_conditioning import adjusted_weights
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from poker_ai_pro.postprior70 import prior
from poker_ai_pro.prebase73 import prior as preprior
from poker_ai_pro.ranges75 import preflop_contexts
from poker_ai_pro.ranges78 import postflop_contexts
from tests.spots55 import _build
from tests.test_ranges75 import inputs


def multi(street):
    return _build("changing_field",4,2,street,dict(
        preflop=[(4,20),(1,20),(2,20),(3,20)],
        flop=[(2,0),(3,30),(4,None),(1,30),(2,30)],
        turn=[(2,0),(3,0),(1,50),(2,50),(3,None)] if street=="river" else []))


class Tree78(TestCase):
    def test_public_card_removal_does_not_rewrite_earlier_audit(self):
        turn = run(multi("turn"),samples=4,refine=False)
        a = multi("river")
        b = deepcopy(a)
        b["input_snapshot"]["state"]["visible_cards"][-1] = "Ks"
        left,right = [run(r,samples=4,refine=False) for r in (a,b)]
        self.assertEqual(set(turn["ranges"]),{1,3})
        self.assertEqual(set(left["ranges"]),{1})
        self.assertTrue(left["future72"]["unified_response"])
        seat = left["ranges"][1]
        steps = seat["route"]
        self.assertEqual(steps[:2],turn["ranges"][1]["route"])
        self.assertEqual(steps,right["ranges"][1]["route"])
        self.assertNotEqual(seat["updated_mass"],right["ranges"][1]["updated_mass"])
        self.assertEqual(seat["legal_combos"],990)
        self.assertEqual([step["range_change"]["combos"] for step in steps],[1225,1081,1035])
        for step in steps:
            for field in ("before_mass","after_mass"):
                self.assertAlmostEqual(sum(step["range_change"][field]),1.)
        flop = steps[1]["postflop"]
        self.assertEqual((flop["active"],flop["board_count"],flop["due"],flop["total"]),(3,3,30,122))
        self.assertEqual(steps[2]["postflop"]["active"],3)
        self.assertEqual(steps[2]["postflop"]["board_count"],4)
        self.assertNotEqual(steps[1]["range_change"]["before_mass"],steps[1]["range_change"]["after_mass"])

    def test_check_call_and_bet_likelihood_applied_exactly_once(self):
        record = _build("one_likelihood",2,1,"river",dict(
            preflop=[(1,18),(2,18)],flop=[(2,24),(1,24)],
            turn=[(2,0),(1,36),(2,36)],river=[(2,0)]))
        bound,route,positions = inputs(record)
        public = bound.state.visible_cards
        pre = preflop_contexts(bound,route,positions)
        post = postflop_contexts(bound,route,positions)
        hands = {("Jc","Td"):1,("Ad","Ac"):1,("7s","2c"):1}
        with patch("poker_ai_pro.g54_conditioning.likelihood",side_effect=AssertionError("double count")):
            weights,audit = adjusted_weights(hands,public,2,positions,route,{},(True,True),6,
                                              lambda:None,preflop=pre,postflop=post)
        self.assertEqual([x["action"] for x in audit["route"]],["call","bet","check","call","check"])
        expected = {}
        for hand in hands:
            expected[hand] = (preprior(hand,**pre[1])[1][1]
                * prior(public[:3],hand,**post[2])[0][2]
                * prior(public[:4],hand,**post[4])[0][1]
                * prior(public[:4],hand,**post[6])[0][1]
                * prior(public[:5],hand,**post[7])[0][1])
        self.assertEqual(weights,{h:max(1,round(p*10_000_000/sum(expected.values())))
                                  for h,p in expected.items()})
        before = audit["route"][2]["range_change"]["after_mass"]
        for a,b in zip(before,audit["route"][3]["range_change"]["before_mass"],strict=True):
            self.assertAlmostEqual(a,b)

    def test_later_reraise_cannot_change_the_limp_prior(self):
        def profile(item,name,*args):
            if name in ("pfr","vpip"):
                return dict(successes=20,opportunities=50,mean=.85 if name=="vpip" else .08,
                            neutral_rate=1/3)
        def seat(moves):
            record = _build("limp",4,1,"preflop",dict(preflop=moves))
            record["input_snapshot"]["replay"]["reviewed_player_ids"]={"4":99}
            history={99:dict(status="PASSED_TO_ENGINE",opportunities=(),modeled_reveals=())}
            with (patch.object(tree,"history_by_id",return_value=history),
                  patch.object(tree,"scan",return_value=[]),
                  patch("poker_ai_pro.g54_conditioning.calibrated_tendency",side_effect=profile)):
                return run(record,history_db="stub",samples=4,refine=False)["ranges"][4]
        before = seat([(4,6)])
        later = seat([(4,6),(1,30),(2,None),(3,None),(4,60)])
        self.assertEqual(before["entry_prior"],dict(sequence=1,metric="vpip",applied=True))
        self.assertEqual(before["entry_prior"],later["entry_prior"])
        self.assertEqual(before["route"],later["route"][:1])
        self.assertEqual(seat([(4,30)])["entry_prior"]["metric"],"pfr")

    def test_sampler_excludes_all_known_cards_and_joint_collisions(self):
        record = multi("turn")
        state = record["input_snapshot"]["state"]
        cards = state["visible_cards"]
        with patch.object(tree,"mask_rank",wraps=mask_rank) as rank:
            result = run(record,samples=12,refine=False)
        self.assertEqual(set(result["ranges"]),{1,3})
        events = [c.args[0] for c in rank.call_args_list]
        self.assertEqual(len(events),12*3)
        for start in range(0,len(events),3):
            board = events[start][:5]
            self.assertEqual(list(board[:4]),cards)
            self.assertEqual(list(events[start+2][-2:]),state["hero_cards"])
            seen = set(board)
            for hand in events[start:start+3]:
                self.assertEqual(hand[:5],board)
                self.assertFalse(seen.intersection(hand[-2:]))
                seen.update(hand[-2:])
            self.assertEqual(len(seen),11)
