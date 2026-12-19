import json
from types import SimpleNamespace as View
from unittest import TestCase
from poker_ai_pro.bots113 import STYLES, make_bot, build_policy, parameters, play_hand


def decision(**opts):
    return View(**dict(dict(seat=3,hand=("Ah","Qc"),board=(),stack=600,bb=6,
        due=6,pot=36,raises=0,position="CO",minimum=12,ceiling=600,
        call=6,history=()),**opts))


class Bots113(TestCase):
    def test_styles_and_json(self):
        self.assertEqual(len(STYLES),10)
        for name in STYLES:
            config = parameters(name,aggression=.35)
            self.assertEqual(parameters(json.loads(json.dumps(config))),config)
        for bad in ["missing",dict(bluff=2),dict(size=float("nan")),dict(traps=.1)]:
            with self.assertRaises(ValueError):
                make_bot(bad)
        with self.assertRaises(ValueError):
            build_policy(["tag"]*8,seed=1,hand=0)

    def test_replay_and_local_decision_index(self):
        view = decision()
        unrelated = decision(history=(View(seat=2),View(seat=4)))
        later = decision(history=(View(seat=3),))
        outcomes = []
        for seed in range(40):
            bot = make_bot("balanced",seed=seed)
            self.assertEqual(bot(view),bot(unrelated))
            outcomes.append((bot(view),bot(later)))
        self.assertTrue(any(a!=b for a,b in outcomes))
        self.assertGreater(len(set(outcomes)),1)

    def test_style_effects_and_legal_targets(self):
        weak = decision(hand=("8h","6c"))
        strong = decision(hand=("Ah","Ad"),stack=90,ceiling=90)
        def count(style,v,kind,**kwargs):
            return sum(make_bot(style,seed=s,**kwargs)(v)[0]==kind for s in range(120))
        self.assertGreater(count("nit",weak,"FOLD"),count("station",weak,"FOLD"))
        self.assertGreater(count("bluffer",weak,"RAISE"),count("tag",weak,"RAISE"))
        self.assertGreater(count("short_stack",strong,"ALL_IN"),100)
        self.assertGreater(count("squid",weak,"FOLD",holders=(1,2,3,4,5,6,7)),
                           count("squid",weak,"FOLD",holders=(1,2,4,5,6,7,8)))
        self.assertEqual(count("trapper",decision(due=0,minimum=None),"CHECK"),120)
        self.assertEqual(make_bot("tag",trap=0,aggression=1)(
            decision(hand=("Ah","Ad"),minimum=12,ceiling=12,stack=12)),("ALL_IN",12))

    def test_end_to_end(self):
        for seed in range(30):
            styles = [list(STYLES)[(seed+i)%10] for i in range(9)]
            result = play_hand(seed,styles,bb=4 if seed%2 else 6)
            self.assertEqual(sum(result.net.values()),-result.rake)
            self.assertEqual(result,play_hand(seed,styles,bb=4 if seed%2 else 6))
