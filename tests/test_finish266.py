"""Synthetic nine-seat all-in checks. No archive, network or player data."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.offline_review import finish266 as finish


class TestPayout266(TestCase):
    def setUp(self):
        self.hand = dict(blinds=[3,6],ante=3,undealt=[],button=3,board=["2s","4d","6c","9c","8h"],
                         showdown=True,streets=["2b3 1b6 9f 8f 7f 6f 5f 4f 3f 2c3 1x","2x 1t30 2c15","",""],
                         pot=69,winner=1,payout=67,net=43,refund=15)
        end = [137,500]+[397]*7
        before = [61,0]+[397]*7
        self.params = dict(hand=self.hand,start=[100,24]+[400]*7,boundary=dict(balances=end,paid=end.copy()),
                           caption=dict(seat=1,net=37,transfers=[]),insurance=dict(
                               seat=1,premium=6,receipts=[dict(seat=1,amount=4),dict(seat=1,amount=2)]),
                           zeros={2:[4,5]},old=[dict(stack_candidates=before.copy())],prepayment=before)

    def test_return_premium_and_separate_rebuy(self):
        original = deepcopy(self.params)
        result,proof = finish._payout(**self.params)
        self.assertEqual(self.params,original)
        self.assertEqual(result["between_hands"],{"2":500})
        self.assertEqual(result["stack_credit_after_insurance"],61)
        self.assertEqual(proof["refunds"],[(1,15)])
        self.assertEqual(proof["balances_after_poker"],[143,0]+[397]*7)

    def test_missing_or_conflicting_cash_flows(self):
        for field,change in (
                ("insurance",{}),
                ("insurance",dict(self.params["insurance"],seat=2)),
                ("insurance",dict(self.params["insurance"],receipts=[dict(seat=1,amount=5)])),
                ("caption",dict(seat=1,net=39,transfers=[])),
                ("caption",dict(seat=2,net=37,transfers=[])),
                ("hand",dict(self.hand,refund=0)),
                ("prepayment",[None,0]+[397]*7),
                ("prepayment",[61,None]+[397]*7),
                ("zeros",{2:[4,4]}),
                ("zeros",{3:[4,5]}),
                ("old",[dict(stack_candidates=[62,0]+[397]*7)])):
            with self.subTest(change=change),self.assertRaises(ValueError):
                finish._payout(**{**self.params,field:change})
        for seat in (1,2):
            case = deepcopy(self.params)
            case["boundary"]["paid"][seat-1]=None
            with self.assertRaises(ValueError):
                finish._payout(**case)

    def test_nine_signed_transfers_are_required(self):
        after = [173,36,109]+[433]*6
        self.params["boundary"] = dict(balances=after,paid=after)
        transfers = [36,36,-288]+[36]*6
        self.params["caption"]["transfers"] = transfers
        hand,proof = finish._payout(**self.params)
        self.assertEqual(hand["squid_debits"],{"3":288})
        self.assertEqual(sum(proof["extras"]["squid_credits"].values()),288)
        self.assertNotIn("between_hands",hand)
        for bad in ([],transfers[:-1],[36,-288,36]+[36]*6,[35,37,-288]+[36]*6,
                    [36,36,-287]+[36]*6):
            self.params["caption"]["transfers"] = bad
            with self.subTest(transfers=bad),self.assertRaises(ValueError):
                finish._payout(**self.params)


class TestBoundary266(TestCase):
    def setUp(self):
        self.times = [i*100_000_000 for i in range(7)]
        self.left = dict(start=0,end=0,parts=[dict(dealer=4)])
        self.right = dict(number=2,start=6,parts=[dict(dealer=3)])
        self.raw = dict(terminal_frames=[0,1],capture93=dict(room="A",reason="initial"),
                        pending_reasons=[],observations=[])
        self.next_part = dict(raw=deepcopy(self.raw),content_hash="next")
        self.info = dict(unit=3,dealt=list(range(1,10)))
        self.board = ["2c","3s","Jh","8c","Ts"]
        self.opening = dict(self.info,stacks=[100]*9,opening=6,sb=2,bb=1,
                            stack_frames={str(s):[6,7] for s in range(1,10)})
        self.rows = {}
        for i in range(6):
            stacks = ([None]*9 if i<2 else [100]*9 if i==2 else [97]*9 if i<5 else [91,94]+[97]*7)
            self.rows[i] = dict(frame=i,capture_ns=self.times[i],status="ok",layout="compact",
                                dealer=4 if i<3 else 3,banner=i<5,room="A",stack_candidates=stacks,
                                board=self.board if i<2 else [False]*5)

    def run_boundary(self):
        with patch.object(finish.route262,"prepare",return_value=self.opening):
            return finish._boundary(self.left,[dict(raw=self.raw)],(self.right,[self.next_part]),
                                    self.times,self.rows,self.info,self.board)

    def test_hand_clock_and_new_postings(self):
        old,proof = self.run_boundary()
        self.assertEqual([r["frame"] for r in old],[0,1])
        self.assertEqual(proof["frames"],[2,3,4,5])
        self.assertEqual(proof["digests"],["next"])
        for i,field,value in ((1,"room","B"),(1,"capture_ns",123),(1,"dealer",3),(1,"banner",False),
                              (2,"stack_candidates",[100]*7+[None,None]),(3,"stack_candidates",[96]*9),
                              (4,"dealer",4),(5,"banner",True),(5,"stack_candidates",[97]*9)):
            saved = self.rows[i][field]
            self.rows[i][field] = value
            with self.subTest(i=i,field=field),self.assertRaises(ValueError):
                self.run_boundary()
            self.rows[i][field] = saved

    def test_conflicting_results_and_crossing_boundary(self):
        old,_ = self.run_boundary()
        receipt = dict(status="repeated",net=[20]+[None]*8,frames=[0,1])
        self.assertEqual(finish._signed(None,receipt,old)["net"],20)
        with self.assertRaises(ValueError):
            finish._signed(None,dict(receipt,frames=[0,2]),old)
        old[-1]["net"] = [21]+[None]*8
        with self.assertRaises(ValueError):
            finish._signed(None,receipt,old)
