"""One malformed reading, with a proof strictly before the bad frame."""
from dataclasses import replace
from unittest import TestCase

from poker_ai_pro.observation import Field
from poker_ai_pro.quarantine209 import isolated_error
from poker_ai_pro.state import StateTracker
from tests.test_money217 import frame
from tests.test_state86 import action
from tests.test_reveal208 import sample


def rows(*, proof="0", noise=None):
    a, s = sample(0)
    result = []
    for n in range(3):
        bad = n==1
        fields = dict(a.fields)
        state = replace(s, evidence=str(n), revision=n+1)
        if bad:
            fields.update({"pot.total": Field(90,.96), "seat.3.stack":Field(),
                           "seat.3.bet":Field(555,.9), "seat.3.name":Field("changed",1)})
            fields.update(noise or {})
            state = replace(state,status="amount_unconfirmed",pot=None,contributions=None,
                            folded217=(3,),prior_folds220=(proof,(3,)) if proof else (),
                            stacks=(1210,1210,None)+(1210,)*6)
        o = replace(a,frame_id=str(n),capture_ns=n*300_000_000,fields=fields)
        result.append((n,o,state))
    return result


class Isolated220(TestCase):
    def test_prior_verified_route_may_supplement_direct_folds(self):
        samples = rows()
        self.assertTrue(isolated_error(samples))
        self.assertEqual(samples[1][1].fields["seat.3.bet"].value,555)
        self.assertFalse(isolated_error(rows(proof=None)))
        self.assertFalse(isolated_error(rows(proof="different")))

    def test_activity_or_inconsistent_action_never_recovered(self):
        self.assertTrue(isolated_error(rows(noise={"hero.call_cost":Field(7,.95)})))
        for name,value in (("hand.external_transfers",True),
                           ("seat.9.stack",999),("seat.9.bet",7),("seat.2.not_dealt",True),
                           ("hand.action_labels",(None,None,"raise")+(None,)*6)):
            with self.subTest(name=name):
                self.assertFalse(isolated_error(rows(noise={name:Field(value,.95)})))

    def test_isolated_zero_never_establishes_a_non_actor(self):
        t = StateTracker(require_table_id=False,game="classic-squid",ante=3,panel_folds=True)
        for n in (1,2):
            o = action(n)
            o.fields["seat.3.stack"] = Field(0,.95)
            s = t.apply(o)
        self.assertEqual(s.status,"ok")
        self.assertNotIn(3,s.all_in220)

    def test_exact_call_depletes_stack_then_reset(self):
        t = StateTracker(require_table_id=False,game="classic-squid",ante=3,panel_folds=True)
        for n in (1,2):
            o = action(n)
            o.fields["seat.3.stack"] = Field(6,.95)
            t.apply(o)
        self.assertEqual(t.apply(frame(3,label="raise",seat=7,stack=6)).status,"ok")
        o = frame(4,label="call",stack=0,bet=12)
        o.fields["pot.total"] = Field(60,.95)
        self.assertIn(3,t.apply(o).all_in220)
        t.invalidate("new_capture")
        self.assertFalse(t.confirmed_all_in220)
        self.assertFalse(t.apply(action(5)).all_in220)
