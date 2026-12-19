from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from poker_ai_pro.observation import Field
from tests import test_dynamic164 as fixtures


class Round218(TestCase):
    def setUp(self):
        f=self.f=fixtures.DynamicEvidence()
        f.setUp()
        f.d=Dynamic164(6,panel_names=True)
        self.assertEqual(f.pair(1,9,(3,)),"verified")

    def read(self, *, missing_counter=False, change=None, gap=False, **kwargs):
        f=self.f
        with patch.object(f.d,"observe"):
            f.frame(kwargs.pop("hand",1),9,kwargs.pop("held",(3,)),**kwargs)
        if missing_counter:
            f.st.squid_remaining=None
            f.o.fields["squid.remaining"]=Field()
        if change:
            change(f)
        return f.d.observe(f.st,f.o,f.ids,gap=gap)

    def test_whole_hand_all_hidden_no_raw_rewrite(self):
        f=self.f
        source=f.o.frame_id
        for _ in range(20):
            row=self.read(missing_counter=True,unknown=range(1,10))
            self.assertEqual(row["status"],"verified",row)
            self.assertEqual(row,f.d(f.st,f.seats,f.o))
            lock=row["locks218"]
            self.assertEqual(lock["source_frame"],source)
            self.assertFalse(lock["cross_hand"])
            self.assertEqual(lock["remaining"],7)
            self.assertEqual(lock["owners"],{str(s):"present" if s==3 else "absent" for s in range(1,10)})
            self.assertIsNone(f.st.squid_remaining)
            self.assertIsNone(f.o.fields["squid.seat.3"].value)
            self.assertIsNone(f.st.squid_owners[2])

    def test_adjacent_winner_and_prior_holder(self):
        for hand in (2,3,4):
            args=dict(hand=hand,unknown=(3,),held=(3,5))
            self.assertEqual(self.read(**args)["status"],"blocked")
            row=self.read(**args)
            self.assertEqual(row["status"],"verified",row)
            lock=row["locks218"]
            self.assertTrue(lock["cross_hand"])
            self.assertEqual(lock["owners"],{"3":"present"})
            self.assertIsNone(lock["remaining"])
            self.assertEqual(row["round"]["holders"], sorted(self.f.d.ledger.seats[i] for i in (3,5)))

    def test_no_cross_hand_absence_counter_skip_or_last_fish(self):
        for options in (dict(hand=2,unknown=(4,)),dict(hand=2,missing_counter=True),
                        dict(hand=3,unknown=(3,)),dict(hand=2,opening=False,unknown=(3,))):
            self.setUp()
            for _ in range(2):
                self.assertNotIn("locks218",self.read(**options))
        self.f.d.reset()
        self.f.pair(5,9,range(1,8))
        for _ in range(2):
            self.assertNotIn("locks218",self.read(hand=6,held=range(1,8),unknown=(3,)))

    def test_gaps_moves_settlement_and_conflicts(self):
        def epoch(f):
            f.ids.occupant_generation[3]+=1
        def room(f):
            f.ids.room=("desktop","other","H5")
        def settlement(f):
            f.o.fields["hand.squid_settlement_animation"]=Field(True,1)
        def conflict(f):
            f.o.fields["squid.seat.3"]=Field(reason="badge_conflict")
        for change in (epoch,room,settlement,conflict):
            self.setUp()
            self.assertNotIn("locks218",self.read(unknown=(3,),change=change))
        self.setUp()
        self.assertNotIn("locks218",self.read(unknown=(3,),gap=True))
        self.assertNotIn("locks218",self.read(unknown=(3,)))
        self.setUp()
        self.assertEqual(self.read(held=(4,))["status"],"blocked")
        self.assertNotIn("locks218",self.read(unknown=(3,)))

    def test_nickname_edit_is_not_a_fish_edit(self):
        self.f.names[2]=75
        self.assertEqual(self.read(unknown=(3,))["locks218"]["owners"],{"3":"present"})
        self.f.d.correct({4},0,0,reason="人工复核")
        self.assertNotIn("locks218",self.read(held=(4,),unknown=(4,)))

    def test_folded_seats_do_not_mask_unknown_opponent(self):
        f=self.f
        def remove(f):
            f.o.fields["seat.3.occupied"]=Field(False,1)
        self.read(unknown=(3,4),missing_counter=True,change=remove)
        packet=f.d.folded_decision217(f.st,f.seats,f.o,{3})
        self.assertEqual(packet["locks218"]["owners"],{"4":"absent"})
        self.assertEqual(packet["locks218"]["remaining"],7)
