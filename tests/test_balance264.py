"""Cross-boundary proof requires a real credit, ante cycle and complete postings."""
from copy import deepcopy
from unittest import TestCase

from poker_ai_pro.offline_review import balance264


class Balance264(TestCase):
    def setUp(self):
        self.left=dict(number=2,end=0,parts=[dict(dealer=4,terminal=[0,1])])
        self.right=dict(number=3,start=5,end=10,parts=[dict(dealer=3)])
        self.raw=dict(capture93=dict(room="table",reason="receipt_obscured"),pending_reasons=[])
        self.items=[dict(raw=deepcopy(self.raw))]
        self.times=[100_000_000*i for i in range(7)]
        self.opening=dict(stacks=[1300,None]+[1300]*7,dealt=list(range(1,10)),opening=5,unit=3,sb=2,bb=1)
        self.rows={}
        for i in range(7):
            amounts=([1300]*9 if i<3 else [1297]*9 if i<5 else [1291,1294]+[1297]*7)
            self.rows[i]=dict(frame=i,capture_ns=self.times[i],dealer=4 if i<4 else 3,
                status="ok",layout="compact",banner=i<5,room="table",stack_candidates=amounts,
                contributions=[6,3]+[0]*7 if i>=5 else [],pot=36 if i>=5 else None)

    def reset(self):
        return balance264.reset(self.left,[dict(raw=self.raw)],self.right,self.items,
                                self.opening,self.times,self.rows)

    def test_unique_payment_and_postings(self):
        original=deepcopy(self.rows)
        proof=self.reset()
        self.assertEqual(proof["frames"],[2,3,4,5,6])
        self.assertEqual(proof["balances"],[1300]*9)
        self.assertEqual(proof["repaired"],[2])
        self.assertEqual(self.rows,original)
        self.assertEqual(list(next(balance264.windows([self.left,self.right],[self.right]))),list(range(7)))

    def test_missing_anchor_two_postings_or_ante(self):
        for i in range(2,7):
            original=self.rows[i]["stack_candidates"][1]
            self.rows[i]["stack_candidates"][1]=None
            self.assertIsNone(self.reset(),i)
            self.rows[i]["stack_candidates"][1]=original
        self.rows[6]["contributions"][0]=0
        self.assertIsNone(self.reset())

    def test_independent_repeated_crops_may_replace_a_missing_stack(self):
        for i in range(2,7):
            r=self.rows[i]
            r["plates264"]={"2":[r["stack_candidates"][1],-4]}
            r["stack_candidates"][1]=None
        self.assertEqual(self.reset()["balances"][1],1300)
        self.rows[5]["plates264"]["2"][0]+=1
        self.assertIsNone(self.reset())

    def test_room_clock_seat_and_transfers_break_the_window(self):
        for change in (dict(room="other"),dict(capture_ns=1),dict(transfers=[9]),
                       dict(room_change=True),dict(dealer=9),dict(squid_animation=True),
                       dict(status="lobby"),dict(frame=2)):
            self.rows[3]=dict(self.rows[3],**change)
            self.assertIsNone(self.reset(),change)
            self.setUp()
        self.items[0]["raw"]["capture93"]["reason"]="reoccupied_seat"
        self.assertIsNone(self.reset())

    def test_return_of_old_dealer_or_late_action_prevents_repair(self):
        self.rows[1]["dealer"]=3
        self.assertIsNone(self.reset())
        self.rows[1]["dealer"]=4
        self.rows[6]["action_labels"]=["fold"]+[None]*8
        self.assertIsNone(self.reset())

    def test_conflicting_stack_cannot_be_voted_away(self):
        self.opening["stacks"][3]=1390
        self.assertIsNone(self.reset())
        self.opening["stacks"][3]=1300
        self.rows[2]["stack_candidates"][3]=1390
        self.assertIsNone(self.reset())
