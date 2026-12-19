"""A prior report can only compare, never infer a payment from the answer."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.history import store
from poker_ai_pro.offline_review import coverage263 as coverage


class PriorCalls(TestCase):
    def setUp(self):
        self.state=dict(video_sha256=store.digest("video"),frames_sha256=store.digest("clock"))
        self.times=[i*100_000_000 for i in range(21)]
        self.event=dict(frame=14,seat=2,street="river",kind="call",amount=None,basis="action_text")
        self.index=dict(number=1,start=7,end=18,parts=[dict(id=20,start=7,end=18,dealer=9)])
        self.group=dict(self.index,parts=[20],route=dict(actions=[self.event]),route_status="pending")
        self.rows=[]
        for i in [10,14,15,16,17]:
            after=i>=16
            self.rows.append(dict(frame=i,street="river",board=["2s","3s","4s","5d","6c"],
                contributions=[15,15 if after else 0]+[0]*7,
                action_labels=["bet","call" if i==14 else None]+["fold"]*7,
                stack_candidates=[120,85 if after else 100]+[40]*7,
                pot=45 if after else 30,pot_display_candidate=45 if after else 30))
        self.raw=dict(sha256=self.state["video_sha256"],capture93=dict(frames_sha256=self.state["frames_sha256"]),
                      start=7,end_frame=18,observations=self.rows)
        self.group["digests"]=[store.digest(self.raw)]

    def compare(self):
        return coverage.prior_calls(self.group,self.index,self.state,{20:self.raw},self.times)

    def assert_route(self,group,amount):
        action=dict(player=2,street="river",kind="call",raw_amount=amount)
        ledger=dict(board=[],button=9,streets=[])
        hist=dict(stacks_before=[],balances_at_next_boundary=[])
        with patch.object(coverage,"_ledger",return_value=(ledger,dict(actions=[action]),{})):
            coverage._compatible(None,dict(review_status="verified",mode="standard"),hist,group,self.index)

    def test_derive_from_evidence_only(self):
        original=deepcopy((self.group,self.raw))
        view=self.compare()
        self.assertEqual((self.group,self.raw),original)
        self.assert_route(view,15)
        self.assertEqual(view["prior_calls265"][0]["money_frame"],16)
        self.assertEqual(view["prior_calls265"][0]["evidence"]["confirmation"],17)
        with self.assertRaises(ValueError):
            self.assert_route(view,16)

    def test_real_amount_never_replaced(self):
        self.event["amount"]=14
        self.assertIs(self.compare(),self.group)
        with self.assertRaises(ValueError):
            self.assert_route(self.compare(),15)

    def test_missing_confirmation_keeps_conflict(self):
        self.rows.pop()
        self.group["digests"]=[store.digest(self.raw)]
        self.assertIs(self.compare(),self.group)
        with self.assertRaises(ValueError):
            self.assert_route(self.compare(),15)

    def test_reject_different_source_or_modified_rows(self):
        self.rows[0]["pot"]=99
        with self.assertRaises(ValueError):
            self.compare()
        self.group["digests"]=[store.digest(self.raw)]
        self.state["video_sha256"]=store.digest("different")
        with self.assertRaises(ValueError):
            self.compare()

    def test_no_crossing_clock_cut_or_later_event(self):
        self.times[12]+=2_000_000_000
        self.assertIs(self.compare(),self.group)
        self.times[12]-=2_000_000_000
        self.group["route"]["actions"].append(dict(kind="fold",seat=3,frame=15))
        self.assertIs(self.compare(),self.group)

