"""Independent replay fixtures; no local recording, player or database required."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro.offline_review import caption262
from poker_ai_pro.offline_review.caption262 import _bright
from poker_ai_pro.offline_review.review182 import _receipt, _tails
from poker_ai_pro.offline_review.settlement262 import validate


def seats(*values):
    return [*values]+[0]*(9-len(values))


def sample(**overrides):
    row=dict(blinds=[3,6],ante=3,undealt=list(range(4,10)),button=3,
             board=["2s","4d","6c","9c","8h"],showdown=True,refund=0)
    return {**row,**overrides}


class Ledger262(TestCase):
    def test_fold_return_topup_and_missing_identity_slot(self):
        h=sample(blinds=[2,4],ante=2,streets=["2b2 1b4 3f 2f"],board=[],
                 winner=1,showdown=False,refund=2,pot=10,payout=10,net=6,
                 between_hands={"2":40},inferred_actions=[3])
        a,b=seats(100,100,100),seats(106,136,98)
        r=validate(h,a,b)
        self.assertEqual(r["refunds"],[(1,2)])
        self.assertEqual(r["balances_after_poker"],seats(106,96,98))
        self.assertEqual(r["actions"][2]["provenance"],"inferred")
        for change in (dict(ante=3),dict(button=2),dict(undealt=[5,6,7,8,9]),
                       dict(between_hands={}),dict(winner=2),dict(payout=9),dict(refund=3),
                       dict(streets=["2b2 1b4 2f 3f"]),dict(streets=["2b2 1b4 3f"]),
                       dict(streets=["2b2 1b4 3f 2f",""]),dict(cards={"9":["2s","3s"]})):
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate({**h,**change},a,b)
        for bad in (a[:-1],seats(100,None,100),seats(100,100,True)):
            with self.assertRaises(ValueError):
                validate(h,bad,b)

    def test_split_showdown(self):
        h=sample(undealt=list(range(3,10)),button=2,board=["As","Ks","Qs","Js","Ts"],
                 streets=["2b3 1b6 2c3 1x","1x 2x","1x 2x","1x 2x"],
                 cards={"1":["2s","2h"],"2":["3s","3h"]},pot=18,payout=18,
                 split=True,winners=[1,2],payouts={"1":9,"2":9},nets={"1":0,"2":0})
        a=seats(100,100)
        self.assertEqual(validate(h,a,a)["payouts"],{1:9,2:9})
        for change in (dict(squid_awarded=True),dict(winners=[1]),dict(cards={"1":["2s","2h"]}),
                       dict(payouts={"1":10,"2":8}),dict(board=["As","Ks","Qs","Js","7d"])):
            with self.assertRaises(ValueError):
                validate({**h,**change},a,a)

    def test_short_raise_no_reopen_and_side_pot(self):
        h=sample(streets=["2b3 1b6 3c6 2c3 1x","2x 1t12 3c12 2r16 1c4 3c4","1t12 3c12","1x 3x"],
                 cards={"1":["Ks","Kc"],"2":["Qs","Qc"],"3":["As","Ac"]},
                 short_all_in=dict(seat=2,street="flop",total=16),gross_pots=[75,24],
                 pot_winners=[3,3],winner=3,net=60,pot=99,payout=97)
        a,b=seats(100,25,100),seats(63,0,160)
        result=validate(h,a,b)
        self.assertEqual(result["eligible"],[[1,2,3],[1,3]])
        self.assertEqual(result["gross_pots"],[75,24])
        for change in (dict(gross_pots=[76,23]),dict(pot_winners=[3,2]),
                       dict(streets=[h["streets"][0],"2x 1t12 3c12 2r16 1r28 3c16","1x 3x","1x 3x"]),
                       dict(cards={"1":["As","Ac"],"3":["Kd","Kh"]})):
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate({**h,**change},a,b)
        with self.assertRaises(ValueError):
            validate(h,seats(100,26,100),seats(63,1,160))

    def test_short_call_and_insurance(self):
        h=sample(undealt=list(range(3,10)),button=2,streets=["2b3 1b6 2c3 1x","1t30 2c15","",""],
                 cards={"1":["Ks","Kc"],"2":["As","Ac"]},pot=48,winner=2,payout=47,
                 net=23,displayed_net=17,refund=15,insurance_premium=6,insurance_seat=2,
                 all_in_call=dict(seat=2,paid=15,street="flop"))
        a,b=seats(100,24),seats(76,41)
        r=validate(h,a,b)
        self.assertEqual(r["balances_after_poker"],seats(76,47))
        self.assertEqual(r["extras"]["insurance"],{2:6})
        self.assertEqual(r["refunds"],[(1,15)])
        for change in (dict(all_in_call=dict(seat=2,paid=14,street="flop")),
                       dict(insurance_premium=5),dict(displayed_net=23),dict(board=h["board"][:-1]),
                       dict(streets=[*h["streets"][:2],"1x",""])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate({**h,**change},a,b)

    def test_unseen_squid_payer_cannot_be_debited(self):
        h=sample(streets=["2b3 1b6 3f 2f"],board=[],winner=1,showdown=False,
                 refund=3,pot=15,payout=15,net=9,squid_credits={"1":36,"3":36},
                 squid_debit_observed=False)
        a,b=seats(100,100,100),seats(145,94,133)
        self.assertEqual(validate(h,a,b)["extras"]["squid_debits"],{})
        with self.assertRaises(ValueError):
            validate({**h,"squid_debits":{"2":72}},a,seats(145,22,133))
        with self.assertRaises(ValueError):
            validate({**h,"squid_credits":{"1":35,"3":37}},a,b)

    def test_exact_allin_call_needs_no_artificial_runout_actions(self):
        h=sample(undealt=list(range(3,10)),button=2,streets=["2b3 1b6 2r21 1c15","","",""],
                 cards={"1":["Ks","Kc"],"2":["As","Ac"]},pot=48,winner=2,payout=47,net=23)
        result=validate(h,seats(100,24),seats(76,47))
        self.assertEqual(len(result["actions"]),4)
        self.assertEqual(result["refunds"],[])
        with self.assertRaises(ValueError):
            validate(h,seats(100,25),seats(76,48))


class Tail262(TestCase):
    def setUp(self):
        self.g=dict(number=1,start=0,parts=[dict(end=2,terminal=[2,3],dealer=4)])
        self.rows={i:dict(status="ok",dealer=4,banner=i<16,
                          board=["As","Kh","4d",False,False],hero=[],net=None,
                          stack_candidates=[None]*9) for i in range(2,23)}
        for i in (12,13):
            self.rows[i]["net"]=[24]+[None]*8
            self.rows[i+2]["net"]=[None,24]+[None]*7
        for i in (17,18):
            self.rows[i]["stack_candidates"]=seats(1024,624)

    def read(self):
        _,tail=next(_tails([self.g],[i*250_000_000 for i in range(30)],[self.g,dict(start=23)]))
        return _receipt(self.g,tail,self.rows)

    def test_late_split_and_recovered_balance(self):
        r=self.read()
        self.assertEqual(r["status"],"repeated")
        self.assertEqual(r["net"][:2],[24,24])
        self.assertEqual(r["net_frames"],{"1":[12,13],"2":[14,15]})
        self.assertEqual(r["stable_stacks"][:2],[1024,624])
        self.assertEqual(r["stack_frames"]["1"],[17,18])
        self.rows[19]["stack_candidates"][0]=995
        self.assertIsNone(self.read()["stable_stacks"][0])
        self.rows[13]["net"][0]=25
        self.assertEqual(self.read()["status"],"conflict")
        self.assertIsNone(self.read()["net"])

    def test_hard_stop(self):
        for change in (dict(dealer=3),dict(room_change=True),dict(squid_animation=True),
                       dict(board=[False]*5,contributions=seats(3,6),pot=36),
                       dict(board=["2s","Kh","4d",False,False]),dict(banner=False)):
            save=self.rows[9]
            self.rows[9]=dict(save,**change)
            with self.subTest(change=change):
                self.assertIsNone(self.read()["net"])
            self.rows[9]=save
        times=[i*250_000_000+2_000_000_000*(i>=8) for i in range(30)]
        _,tail=next(_tails([self.g],times,[self.g]))
        self.assertEqual(tail,list(range(2,8)))


class Compact262(TestCase):
    def setUp(self):
        self.group=dict(number=1,start=0,parts=[dict(end=1,dealer=4,terminal=[2])])
        self.canvas=np.zeros((984,556,3),dtype=np.uint8)
        self.ink=np.ones((1,6,1),dtype=np.float32)
        self.reader=caption262.CaptionReader()
        self.marker=self.enterContext(patch.object(caption262,"_marker",return_value=.97))
        self.room=self.enterContext(patch.object(caption262,"_room",return_value=self.ink))
        self.geometry=self.enterContext(patch.object(caption262,"table_geometry",return_value="compact"))
        self.dealer=self.enterContext(patch.object(self.reader,"_dealer",return_value=4))
        self.enterContext(patch.object(caption262,"winner_nets",return_value=[None,77]+[None]*7))
        self.bright=self.enterContext(patch.object(caption262,"_bright",return_value=None))

    def row(self,i,masked=False,**change):
        row=dict(frame=i,capture_ns=i*200_000_000,status="ok",layout="compact",dealer=4,
                 board=[False]*5,pot=None,hero=[],banner=True,net=None,contributions=[None]*9)
        if masked:
            row.update(status="layout_mismatch",layout=None,dealer=None,banner=None,
                       stack_candidates=[123]*9)
        row.update(change)
        self.reader.inspect(row,None,self.canvas)
        return row

    def receipt(self,*rows):
        return _receipt(self.group,list(range(2,2+len(rows))),{r["frame"]:r for r in rows})

    def test_masked_frames_keep_original_status_and_only_receipt(self):
        self.assertNotIn("caption_probe262",self.row(1,True))
        anchor=self.row(2)
        a,b=self.row(3,True),self.row(4,True)
        self.assertEqual(a["status"],"layout_mismatch")
        self.assertIsNone(a["net"])
        self.assertEqual(a["caption_probe262"]["kind"],"masked")
        r=self.receipt(anchor,a,b)
        self.assertEqual((r["status"],r["net"][1]),("repeated",77))
        self.assertEqual(r["stable_stacks"],[None]*9)
        self.assertFalse(r["stack_frames"])
        self.assertIsNone(self.receipt(dict(anchor,banner=False),a,b)["net"])
        self.assertIsNone(self.receipt(anchor,dict(a,room_change=True),b)["net"])
        self.assertIsNone(self.receipt(anchor,dict(a,status="lobby"),b)["net"])

    def test_reject_changed_room_missing_dealer_weak_caption_gap_and_other_table(self):
        changed=self.ink.copy()
        changed[0,5,0]=.93
        for field,value in (("room",changed),("room",None),("dealer",5),("dealer",None),
                            ("marker",.45),("geometry","full")):
            with self.subTest(field=field,value=value):
                target=getattr(self,field)
                saved=target.return_value
                anchor=self.row(2)
                target.return_value=value
                row=self.row(3,True)
                target.return_value=saved
                self.assertNotIn("caption_probe262",row)
                self.assertIsNone(self.receipt(anchor,row,self.row(4,True))["net"])
        self.row(2)
        self.assertNotIn("caption_probe262",self.row(4,True))
        self.row(5)
        self.assertNotIn("caption_probe262",self.row(6,True,capture_ns=4_000_000_000))

    def test_two_transition_frames_never_supply_amounts(self):
        anchor=self.row(2)
        self.marker.return_value=.65
        a=self.row(3,banner=None,layout=None,status="table_layout_unconfirmed")
        b=self.row(4,banner=False)
        self.marker.return_value=.99
        self.bright.side_effect=[89]+[None]*8
        c=self.row(5)
        self.bright.side_effect=None
        d=self.row(6,net=[89]+[None]*8)
        r=self.receipt(anchor,a,b,c,d)
        self.assertEqual(r["status"],"repeated")
        self.assertEqual(r["net_frames"]["1"],[5,6])
        self.assertEqual(r["tail_frames"],[2,5,6])
        self.marker.return_value=.60
        self.assertNotIn("caption_probe262",self.row(7,banner=False,pot=120))
        self.assertIsNone(self.receipt(anchor,a,dict(b,dealer=5),c,d)["net"])

    def test_thresholds_require_consensus_and_full_sign(self):
        canvas=np.zeros((100,100,3),dtype=np.uint8)
        canvas[21:42,14:86]=[0,190,210]
        # Invoke the real reader on a yellow region without signed glyphs.
        self.assertIsNone(_bright(canvas,50,50))
        for values,expected in (([None,None,34,34,34,None],34),
                                ([None,None,34,34,None,None],None),
                                ([38,None,34,34,34,34],None)):
            with self.subTest(values=values),patch.object(caption262,"_read",side_effect=values):
                self.assertEqual(_bright(canvas,50,50),expected)
