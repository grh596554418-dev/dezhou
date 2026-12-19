import json
from math import sqrt
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.bots113 import play_hand
from poker_ai_pro.duel116 import compare
from poker_ai_pro import prebase73


class Duel(TestCase):
    def test_full_seat_swap_button_rotation_and_statistics(self):
        result=compare(67,18,left="lag",right="nit",others=["tag"],workers=1)
        deltas=[]
        for i in range(18):
            left=play_hand(67+i,["lag"]+["tag"]*7+["nit"],button=1+(-i)%9)
            right=play_hand(67+i,["nit"]+["tag"]*7+["lag"],button=1+(-i)%9)
            deltas.append((left.net[1]-left.net[9]+right.net[9]-right.net[1])/12)
        self.assertEqual(result["deltas_bb"],deltas)
        self.assertEqual((result["hands"],result["complete"]),(36,18))
        mu=sum(deltas)/18
        var=sum((d-mu)**2 for d in deltas)/17
        self.assertAlmostEqual(result["mean_bb"],mu)
        self.assertAlmostEqual(result["variance"],var)
        self.assertAlmostEqual(result["ci95"][0],mu-1.96*sqrt(var/18))

    def test_symmetry_spawn_and_same_policy_zero(self):
        for squid,n in ((False,20),(True,3)):
            args=dict(seed=401,hands=n,squid=squid,bb=4)
            new=dict(style="tag",bluff=.18)
            old=compare(**args,left=new,workers=1)
            self.assertEqual(old,compare(**args,left=new))
            inverse=compare(**args,right=new,left="tag",workers=1)
            self.assertEqual(inverse["deltas_bb"],[-d for d in old["deltas_bb"]])
            equal=compare(**args,left=new,right=new,workers=1)
            self.assertEqual(equal["deltas_bb"],[0.]*n)
            self.assertEqual(equal["ci95"],[0.,0.])

    def test_truncated_and_single_unit_not_false_precision(self):
        row=compare(1,3,squid=True,max_hands=1,workers=1)
        self.assertEqual(row["excluded_seeds"],[1,2,3])
        self.assertIsNone(row["mean_bb"])
        self.assertIsNone(row["ci95"])
        one=compare(2,1,workers=1)
        self.assertIsNone(one["se"])
        self.assertIsNone(one["variance"])

    def test_real_prior_is_exercised(self):
        with patch.object(prebase73,"plan",wraps=prebase73.plan) as called:
            result=compare(230,2,squid=True,left="v110",workers=1)
        self.assertTrue(called.called)
        self.assertEqual(result["complete"],2)
        json.dumps(result,allow_nan=False)

    def test_configuration_rejected_before_play(self):
        for kwargs in (dict(others=[]),dict(right="missing"),dict(workers=True),
                       dict(left=dict(style="tag",size=-1))):
            with self.assertRaises(ValueError):
                compare(7,1,**kwargs)
