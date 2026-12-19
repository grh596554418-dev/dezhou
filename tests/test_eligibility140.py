from unittest import TestCase
from poker_ai_pro.state import StateTracker
from poker_ai_pro.observation import Field
from tests.test_squid86 import view


def opening(prior,current,**options):
    t = StateTracker(require_table_id=False,ante=3,game="classic-squid")
    for i in [1,2]:
        t.apply(view(i,holders=prior))
    for i in [3,4]:
        obs = view(i,holders=current,button=9,**options)
        t.apply(obs)
    return t


class Eligibility140(TestCase):
    def test_one_award_and_same_holders(self):
        for new,delta in [((1,3),[]),((1,3,4),[4])]:
            t = opening((1,3),new)
            self.assertEqual(t.eligibility140["status"],"continuous")
            self.assertEqual(t.eligibility140["gained"],delta)
            self.assertEqual(t.state.status,"ok")

    def test_loss_swap_or_multiple_new_holders_block(self):
        for changed in [(1,),(1,2),(1,3,4,5)]:
            t = opening((1,3),changed)
            self.assertEqual(t.eligibility140["status"],"conflict")
            self.assertIsNone(t.state.squid_owners)
            self.assertIsNone(t.state.hero_to_act)
            obscured = view(5,button=9)
            obscured.fields["dealer"] = Field()
            t.apply(obscured)
            self.assertEqual(t.apply(view(6,holders=changed,button=9)).status,"squid_eligibility_conflict")

    def test_no_bridge_across_room_or_rollover(self):
        moved = opening((1,3),(2,),room="other")
        self.assertNotEqual((moved.eligibility140 or {}).get("status"),"conflict")
        t = opening(tuple(range(1,8)),())
        self.assertEqual(t.eligibility140["reason"],"possible_rollover")
        self.assertEqual(t.state.status,"ok")

    def test_covered_badge_never_serves_as_new_anchor(self):
        t = opening((1,3),(1,3),covered=(1,))
        self.assertEqual(t.eligibility140["status"],"unknown")
        self.assertIsNone(t._round140.anchor)
