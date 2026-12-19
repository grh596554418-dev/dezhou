"""Visibility, layer caps and guarded responses on simulated postflop streets."""
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, postprior70
from poker_ai_pro.continuation73 import continue_streets
from poker_ai_pro.g54.poker_math.settlement import layer_pots
from poker_ai_pro.g54_offline_tree import betting_round, evaluate
from poker_ai_pro.response55 import choose, probabilities
from tests.spots55 import table


BOARD = ("2s","7h","Kd","9c","3s")
HAND = ("4c","5d")


def heads_up(shown, roll, board=BOARD, hand=HAND, **changes):
    k = max(3,shown+1)
    opts = dict(active={1,2},final={1:100,2:100},order=[2,1],
                capacity={1:400,2:400},positions={1:"BTN",2:"BB"},
                board=board,shown=shown,holes={1:hand,2:("6c","8s")},ante=6,bb=6,
                rolls={i:[.1,roll,.6,.6] for i in range(k,6)},play=betting_round,
                unified_response=True)
    def opening(public,private,position,due,*args):
        if due:
            raise AssertionError("Priced response bypassed the trained prior")
        return ("BET",6) if len(public)==k else ("CHECK",0)
    with patch("poker_ai_pro.future72.choose",side_effect=opening):
        return continue_streets(**dict(opts,**changes))


class UnifiedFuture(TestCase):
    def test_price_response_matches_current_street_and_reveals_only_prefix(self):
        for shown,k in ((0,3),(3,4),(4,5)):
            args = dict(position="BTN",due=6,call=6,minimum=12,active=2,callers=0,
                        raises=1,facing=(6,206,2),total=212,stack=300,last=True,bb=6)
            (fold,match,raise_mass),target = postprior70.prior(BOARD[:k],HAND,**args)
            old = probabilities(BOARD[:k],HAND,"BTN",6,6,12,2,0,1,(6,206,2),212,300,True,6)
            if k<5:
                self.assertLess(fold,old["FOLD",0])
            self.assertGreater(raise_mass,0.)
            for roll,expected in ((1.-fold/2,("FOLD",0)),(raise_mass+match/2,("CALL",6)),
                                  (raise_mass/2,("RAISE",target))):
                with patch.object(postprior70,"prior",wraps=postprior70.prior) as prior:
                    events = heads_up(shown,roll)[2][0][1]
                self.assertEqual(events[1],(1,*expected))
                first = prior.call_args_list[0]
                self.assertEqual(first.args,(BOARD[:k],HAND))
                self.assertEqual(first.kwargs,dict(args,defer_river_guard=True))

    def test_unchanged_river_probabilities_preserve_old_uniform_intervals(self):
        # Weak private cards on an unpaired, beatable river: no protection
        # or flop/turn smoothing applies. Compare identical random draws.
        args = (BOARD,HAND,"BTN",6,6,12,2,0,1,(6,206,2),212,300,True)
        original = probabilities(*args,6)
        draws = [0.,.001,.014,.15,.31,.5,.99,.999999]
        draws.append(original["RAISE",115])
        for roll in draws:
            expected = choose(*args,roll,6)
            actual = heads_up(4,roll)[2][0][1][1]
            self.assertEqual(actual,(1,*expected))

    def test_two_side_pots_price_is_local_to_each_respondent(self):
        # One preflop short stack, two deep responders and a second short
        # stack that can only add 30 to the current street.
        def play(raise_to):
            hands = {2:("6h","Tc"),3:("As","Kh"),4:HAND,5:("5s","7s")}
            seen = {}
            def response(public,hand,**context):
                self.assertEqual(public,BOARD[:3])
                seen[hand] = context
                if hand==hands[3]:
                    return (0.,0.,1.),raise_to
                return (0.,1.,0.),context["minimum"]
            def opening(public,*_):
                return ("BET",80) if len(public)==3 else ("CHECK",0)
            with (patch("poker_ai_pro.future72.choose",side_effect=opening),
                  patch.object(postprior70,"prior",side_effect=response)):
                live,wagers,_,_,refund = continue_streets({1,2,3,4,5},{1:5,2:20,3:20,4:20,5:20},
                    order=[2,3,4,5,1],capacity={1:5,2:400,3:400,4:50,5:400},
                    positions={},board=BOARD,shown=0,holes=hands,ante=15,bb=6,
                    rolls={k:[.5]*20 for k in (3,4,5)},play=betting_round,unified_response=True)
            self.assertEqual(refund,0)
            pots = layer_pots(dict.fromkeys(live,3),wagers,live,merge=True)
            self.assertEqual([p.gross for p in pots],[40,180,3*(raise_to-30)])
            self.assertEqual(pots[-1].eligible,(2,3,5))
            return seen[HAND],seen[hands[5]]
        short1,deep1 = play(160)
        short2,deep2 = play(220)
        self.assertEqual(short1,short2)
        self.assertEqual((short1["due"],short1["total"],short1["facing"]),(30,160,(0,130,3)))
        self.assertEqual((deep1["total"],deep1["facing"]),(370,(80,180,3)))
        self.assertEqual((deep2["total"],deep2["facing"]),(430,(140,180,3)))

    def test_overbet_refund_and_short_call_on_every_street(self):
        for shown,k in ((0,3),(3,4),(4,5)):
            with patch.object(postprior70,"prior",return_value=((0.,1.,0.),None)) as prior:
                active,wagers,trace,_,refund = heads_up(shown,.6,capacity={1:104,2:400})
            self.assertEqual((active,wagers,refund),({1,2},{1:104,2:104},2))
            self.assertEqual(trace,[(k,[(2,"BET",6),(1,"CALL",4)])])
            ctx = prior.call_args.kwargs
            self.assertEqual((ctx["due"],ctx["call"],ctx["total"],ctx["facing"]),(4,4,210,(4,206,2)))

    def test_river_protection_uses_fast_search_and_preserves_raises(self):
        for board,hand in [(("Th","Jh","Qh","Kh","Ah"),HAND),
                           (("Th","Jh","Qh","7d","3c"),("Kh","Ah"))]:
            with patch.object(postprior70,"river_edge",side_effect=AssertionError("sorted runout")):
                for limit in (1,3):
                    trace = heads_up(4,.999999,board,hand,max_raises=limit)[2]
                    self.assertEqual(trace[0][1][1],(1,"CALL",6))
                event = heads_up(4,0.,board,hand)[2][0][1][1]
                self.assertEqual(event[1],"RAISE")
                self.assertGreaterEqual(event[2],12)

    def test_no_invest_plan_and_legal_short_raise(self):
        with patch.object(postprior70,"prior",side_effect=AssertionError("forced zero spend")):
            active,wagers,_,_,refund = heads_up(3,.9,no_invest=1)
        self.assertEqual((active,wagers,refund),({2},{1:100,2:100},6))
        trace = heads_up(3,0.,capacity={1:109,2:400})[2]
        self.assertEqual(trace[0][1][1],(1,"ALL_IN",9))

    def test_training_opt_in_preserves_legacy_default(self):
        record = table(3,"flop")
        self.assertTrue(base73.run(record,samples=12,refine=False)["future72"]["unified_response"])
        self.assertNotIn("unified_response",evaluate(record,samples=12,continuation=True)["future72"])
