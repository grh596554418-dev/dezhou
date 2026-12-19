from unittest import TestCase
from poker_ai_pro.preprior70 import prior
from poker_ai_pro.pf_ranges import CLASSES, COMBOS, hand_class


def response(hand=("9c","9h"), **kwargs):
    values=dict(position="CO", due=36, call=36, minimum=66, active=5,
                callers=0, raises=1, facing=(30,36,5), total=72,
                stack=600, last=False, bb=6, all_in=False)
    values.update(kwargs)
    return prior(hand, **values)


class TestPreprior70(TestCase):
    def test_all_classes(self):
        classes={hand_class(cards):cards for cards in COMBOS}
        self.assertEqual(set(classes),set(CLASSES))
        for hand in classes.values():
            for count in (1,2,3):
                kind, dist, target=response(hand,raises=count)
                self.assertEqual(kind, "first" if count==1 else "reraise")
                self.assertAlmostEqual(sum(dist),1)
                self.assertTrue(all(0<=x<=1 for x in dist))
                self.assertTrue(66<=target<=600)

    def test_price_and_prior_callers(self):
        odds=response()[1][0]
        self.assertLess(response(total=108,callers=1)[1][0], odds)
        self.assertLess(response(last=True)[1][0],odds)
        self.assertLess(response(position="BTN")[1][0],odds)
        self.assertGreater(response(raises=2)[1][0],odds)
        self.assertGreater(response(raises=3)[1][0],response(raises=2)[1][0])
        self.assertLess(response(("As","Ks"))[1][0],response(("As","Kd"))[1][0])

    def test_jam_and_short_call(self):
        jam=dict(due=600,call=600,total=636,minimum=None,all_in=True,
                 active=2,last=True,facing=(594,36,5))
        self.assertEqual(response(("Ac","Ad"),**jam),("deep_all_in",(0.,1.,0.),None))
        self.assertLess(response(("Kc","Kd"),**jam)[1][0],response(("2c","2d"),**jam)[1][0])
        short=dict(jam,stack=60,call=60,total=96)
        k,p,t=response(**short)
        self.assertNotEqual(k,"deep_all_in")
        self.assertIsNone(t)
        self.assertEqual(p[2],0.)
        self.assertAlmostEqual(sum(p),1.)

    def test_reopen_and_raise_size(self):
        _,dist,t=response(("Ac","Ad"))
        self.assertGreater(t,66)
        self.assertGreater(dist[2],0)
        self.assertEqual(response(("Ac","Ad"),minimum=None)[1],(0.,1.,0.))
        self.assertEqual(response(("Ac","Ad"),minimum=60,stack=60)[2],60)
        with self.assertRaises(ValueError):
            response(due=0)
