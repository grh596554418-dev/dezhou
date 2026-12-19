from unittest import TestCase
from poker_ai_pro.state import StateTracker
from poker_ai_pro.observation import Field
from poker_ai_pro.money137 import crosscheck
from tests.test_state86 import action


def ready():
    tracker = StateTracker(require_table_id=False,game="classic-squid",ante=3)
    tracker.apply(action(1))
    tracker.apply(action(2))
    return tracker


class Money137(TestCase):
    def test_balanced_pot_does_not_hide_wrong_stack(self):
        t = ready()
        prior = t.balanced["preflop"]
        obs = action(3)
        obs.fields["seat.2.stack"] = Field(2333,.97)
        s = t.apply(obs)
        self.assertEqual(s.status,"amount_unconfirmed")
        self.assertIsNone(s.contributions)
        self.assertIn("2",s.money_conflict)
        self.assertEqual(t.balanced["preflop"],prior)
        again = action(4)
        again.fields["seat.2.stack"] = Field(2333,.97)
        self.assertEqual(t.apply(again).status,"amount_unconfirmed")
        self.assertEqual(t.apply(action(5)).status,"ok")

    def test_button_price_cannot_veto_reconciled_wagers(self):
        for amount,expected in [(6,"ok"),(7,"ok"),(True,"ok")]:
            t = ready()
            obs = action(3)
            obs.fields["hero.call_cost"] = Field(amount,.95)
            self.assertEqual(t.apply(obs).status,expected)

    def test_short_stack_and_unknowns(self):
        t = ready()
        s = t.state
        def check(stack,price):
            return crosscheck(s,"new","preflop",s.seats,s.contributions,
                              (stack,*s.stacks[1:]),True,price)
        self.assertIsNone(check(4,4))
        self.assertIsNone(check(None,4))
        self.assertIsNone(check(4,6))
        self.assertIsNone(check(None,9))

    def test_balanced_increase_with_exact_debit(self):
        t = ready()
        obs = action(3)
        obs.fields.update({"seat.2.stack":Field(2328,.95),"seat.2.bet":Field(6,.96),
                           "pot.total":Field(48,.98)})
        self.assertEqual(t.apply(obs).status,"ok")
