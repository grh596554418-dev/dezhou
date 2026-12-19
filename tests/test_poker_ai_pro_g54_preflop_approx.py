from unittest import TestCase

from poker_ai_pro.g54_preflop_approx import Assumptions, category, drop_refund, response_probability, round_value


class G54PreflopApproximationTests(TestCase):
    def test_excess_is_returned_and_cash_and_squid_award_are_separate(self):
        wagers = {1:100,2:30,3:6}
        self.assertEqual(drop_refund(wagers),(1,70))
        self.assertEqual(wagers,{1:30,2:30,3:6})
        holders = {3,6,7,8}
        self.assertEqual(round_value(holders,{1,3},{1:(2,),3:(1,)},1),36.)
        self.assertEqual(round_value(holders,{1,3},{1:(1,),3:(1,)},1),36-324/5)

    def test_sticky_large_raise_assumption_does_not_change_small_raise(self):
        stable, stress = Assumptions("baseline"), Assumptions("stress",large_raise_calls=2.35)
        self.assertEqual(response_probability("RAISE",24,6,1,3,stable,{}),
                         response_probability("RAISE",24,6,1,3,stress,{}))
        self.assertGreater(response_probability("RAISE",60,6,1,3,stress,{}),
                           response_probability("RAISE",60,6,1,3,stable,{}))
        self.assertEqual(category(("As","Ks")),3)

    def test_multiway_fallback_keeps_raise_type_and_uses_distinct_hand_weight(self):
        from poker_ai_pro.history.raise_responses import response_levels, response_mix, shrunk_response

        rows = [dict(hand_id=i//3,seq=i,player_id=2,action="call",position="BB",active=4,
                     prior_call=False,raise_number="first",size="<=pot",depth=None) for i in range(15)]
        rows += [dict(rows[0],raise_number="reraise"),dict(rows[0],active=2)]
        group, personal, trace = response_levels(rows,kind="first",active=5,position="CO",
                                                prior=True,size=">pot",depth=">100bb",player=2)
        self.assertEqual(trace["chosen_group"],"same_format")
        self.assertEqual(trace["group_unknown_depth"],15)
        self.assertEqual(trace["levels"]["exact_depth"]["opportunities"],0)
        self.assertEqual(len(group),15)
        self.assertFalse(personal)
        mix = response_mix(group,cap=.25)
        self.assertAlmostEqual(mix[0],5/41)
        rates = shrunk_response((.7,.2,.1),mix)
        self.assertAlmostEqual(sum(rates),1.)
        self.assertGreater(rates[1],.2)

    def test_panel_route_rejects_after_decision_evidence(self):
        from poker_ai_pro.g54_preflop_approx import validate_route

        action = dict(street="preflop",seat=3,kind="fold")
        replay = dict(frame=1664,actions=[action],panel_route=[dict(action,evidence="1663:1664:action_text")])
        validate_route(replay)
        replay["panel_route"][0]["evidence"] = "1663:1665:action_text"
        with self.assertRaisesRegex(ValueError,"beyond"):
            validate_route(replay)
