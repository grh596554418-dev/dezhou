"""Only a settlement animation with independent matching seats may preserve a local token."""
from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro.observation import Field
from tests import test_dynamic164 as fixtures


class Bridge205(TestCase):
    def simulate(self, issue=None):
        f = fixtures.DynamicEvidence()
        f.setUp()
        f.names = [None]*9
        f.pair(1,9,(7,),7)
        original = f.d.ledger.seats[7]
        face = "ffff00110077"
        def feed(stage, gap=False):
            incoming = stage == "next"
            with patch.object(f.d,"observe"):
                f.frame(2 if incoming else 1,9,(7,),7)
            if incoming:
                f.st.dealer = 9
                f.o.fields["dealer"] = Field(9,.9)
                for seat in (7,8,9):
                    bet = {7:6,8:3,9:0}[seat]
                    f.o.fields[f"seat.{seat}.bet"] = Field(bet,.9)
                if issue == "badge":
                    f.o.fields["squid.seat.7"] = Field("absent",.9,reason="clear_badge_area")
            if stage=="close":
                f.st.status = "hand_settled"
                f.st.hand_id = None
                f.o.fields["hand.settlement_banner"] = Field(True,.9)
                if issue == "vacant":
                    f.o.fields["seat.7.occupied"] = Field(False,.9)
            f.o.fields["seat.7.stack"] = Field((192 if issue=="amount" else 191) if incoming else 200,.9)
            image = "0000ffeeffaa" if incoming and issue=="portrait" else face
            f.o.fields["seat.7.avatar_signature"] = Field(image,.9)
            return f.d.observe(f.st,f.o,f.ids,gap=gap)
        feed("old")
        feed("old")
        if issue != "no_close":
            feed("close",gap=issue=="gap")
        f.ids.occupant_generation[7] += 1
        if issue == "name":
            f.names[6]=123
        for _ in range(4):
            result = feed("next")
        return result, original, f.d

    def test_recover_after_animation(self):
        result, original, dyn = self.simulate()
        self.assertEqual(result["status"],"verified")
        self.assertEqual(dyn.ledger.seats[7],original)
        self.assertEqual(dyn.ledger.current.holders,{original})
        self.assertEqual(dyn.ledger.current.total,8)

    def test_require_whole_proof(self):
        for kind in ("no_close","amount","portrait","badge","gap","vacant","name"):
            with self.subTest(issue=kind):
                result, _, dyn = self.simulate(kind)
                self.assertEqual(result["status"],"blocked")
                self.assertEqual(dyn.ledger.hand_id,"desktop:1")
