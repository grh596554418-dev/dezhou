from types import SimpleNamespace as Obj
from unittest import TestCase

from poker_ai_pro.observation import Observation
from tests.test_live87 import add, posts, POSITIONS


def missing(prefix, index, stamp, source="desktop"):
    obs = Observation(f"raw:{index}",source,stamp,"layout",{},"layout_mismatch")
    prefix.capture(index,obs,Obj(hand_id=None,street=None))


def end(prefix, index=13, stamp=3_100_000_000):
    return add(prefix,index,(6,3,0,0,0),(None,)*5,stamp=stamp)


class Continuity207(TestCase):
    def test_read_failure_not_a_capture_failure_or_a_recoverable_action(self):
        p = posts()
        missing(p,11,1_700_000_000)
        missing(p,12,2_400_000_000)
        state = end(p)
        event, = p.timeline207.events
        self.assertEqual((event["kind"],event["max_interval_ns"]),("recognition_gap",700_000_000))
        self.assertEqual([r["frame"] for r in p.rows],[10,13])
        self.assertFalse(event["recovered"])
        self.assertEqual(p.actions(state,POSITIONS)[0].kind,"unknown")

    def test_real_drop_equal_timestamp_and_incomplete_chain_remain_blocked(self):
        for stamp, index, reason in [(3_000_000_000,11,"capture_gap"),
                                     (1_000_000_000,11,"capture_gap"),
                                     (1_900_000_000,12,"unverified_gap")]:
            p = posts()
            missing(p,index,stamp)
            state = end(p,index+1)
            self.assertEqual(p.timeline207.events[0]["kind"],reason)
            self.assertTrue(p.blocked_reason)
            self.assertFalse(p.stack_evidence(state,()))

    def test_new_hand_drops_unbound_evidence_and_first_hard_reason_wins(self):
        p = posts()
        p.mark_gap("worker")
        missing(p,11,1_700_000_000)
        missing(p,12,2_400_000_000)
        end(p)
        self.assertEqual(p.blocked_reason,"worker")
        add(p,14,(6,3,0,0,0),(None,)*5,stamp=3_300_000_000,hand="new")
        self.assertFalse(p.timeline207.events)
        self.assertFalse(p.blocked_reason)
