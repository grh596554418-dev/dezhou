from unittest import TestCase
from poker_ai_pro.replay_actions import attach_wagers


class Wager227(TestCase):
    def compare(self, value=42, prior="check", **overrides):
        old = dict(frame=8, contributions=(42,0,0), collected=60,
                   stack_candidates=(200,100,300), direct209=(200,100,300),pot=102)
        row = dict(old,frame=9,contributions=(42,value,0),pot=102+value,street="flop",
                   stack_candidates=(200,100-value,300),direct209=(200,100-value,300),
                   action_labels=(None,None,None))
        row.update(overrides)
        events = []
        latest = {2:dict(kind=prior,amount=0,frame=5)}
        attach_wagers(events,latest,set(),old,row,{},recover_unlabeled=True)
        return events

    def test_call_after_check(self):
        event, = self.compare()
        self.assertEqual((event["kind"],event["amount"],event["prior_money_frame"]),("call",42,8))

    def test_raise_after_check(self):
        self.assertEqual(self.compare(90)[0]["kind"],"raise")

    def test_must_be_unique_and_balanced(self):
        for values in [dict(pot=143),dict(direct209=(200,None,300)),dict(frame=11),
                       dict(folded217=(2,)),dict(value=19),dict(collected=61),
                       dict(contributions=(42,42,1),pot=145)]:
            self.assertFalse(self.compare(**values))
