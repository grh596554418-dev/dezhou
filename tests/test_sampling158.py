from contextvars import Context
from random import Random
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import sampling76 as s, engine121
from tests.test_engine121 import views, deal


def draw(rng):
    return s.deal(rng, (0.,0.), ((1,(1,2),2),(2,(1,2),2)), ("ab","cd"), (3,12))


class Blocked:
    def __init__(self, success=None):
        self.count=0
        self.success=success

    def random(self):
        self.count+=1
        return .9 if self.count==self.success else 0.


class TrainingBudget(TestCase):
    def test_same_stream_for_old_successes(self):
        for seed in range(50):
            a,b=Random(seed),Random(seed)
            expected=draw(a)
            with s.training_budget():
                self.assertEqual(draw(b),expected)
            self.assertEqual(a.getstate(),b.getstate())

    def test_resumes_next_proposal_and_is_bounded(self):
        with s.training_budget():
            self.assertEqual(draw(Blocked(4000)),({1:"ab",2:"cd"},2000))
            with self.assertRaisesRegex(ValueError,"budget exceeded"):
                Context().run(draw,Blocked(4000))
            impossible=Blocked()
            with self.assertRaisesRegex(ValueError,"budget exceeded"):
                draw(impossible)
            self.assertEqual(impossible.count,2*(200000-1))

    def test_only_offline_engine_and_reset_on_exception(self):
        def fail(*args,**kwargs):
            self.assertEqual(draw(Blocked(4000))[1],2000)
            raise ValueError("fixture")
        with patch.object(engine121.base73,"run",fail):
            with self.assertRaisesRegex(engine121.EngineError,"fixture"):
                engine121.policy(samples=None)(views(deal(19))[0])
        regular=Blocked(4000)
        with self.assertRaisesRegex(ValueError,"budget exceeded"):
            draw(regular)
        self.assertEqual(regular.count,2*(2000-1))

