"""Live and archived frames share the same wager-only price."""
from unittest import TestCase

from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.decision_inputs import select_inputs
from poker_ai_pro.offline_review.review import visible_price
from poker_ai_pro.state import StateTracker
from tests.test_state86 import action


class Price233(TestCase):
    def test_opening_and_price_ignore_button(self):
        for button in (None, 0, 6, 351):
            t = StateTracker(require_table_id=False, game="classic-squid", ante=3, panel_folds=True)
            for n in (1, 2):
                o = action(n)
                o.fields["table_id"] = Field("111111", .9)
                if button is None:
                    del o.fields["hero.call_cost"]
                else:
                    o.fields["hero.call_cost"] = Field(button, .99)
                state = t.apply(o)
            self.assertEqual(state.status, "ok")
            self.assertEqual(t.squid_evidence86["opening"]["call_cost"], 6)
            for stack, due in ((1185, 6), (4, 4), (None, None)):
                o.fields["seat.1.stack"] = Field(stack, .95)
                price, flags = visible_price(o, select_inputs(o, state), 1)
                self.assertEqual(dict(price).get("call_cost"), due)
                self.assertNotIn("hero.call_cost", flags)
            o.fields["seat.1.stack"] = Field(1185, .95)
            o.fields["pot.total"] = Field(999, .95)
            self.assertEqual(visible_price(o, select_inputs(o, state), 1), ((), ()))
