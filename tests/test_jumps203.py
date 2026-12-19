"""A late pixel overlay must not bypass normal multi-frame checks."""
from copy import deepcopy
from unittest import TestCase

from tests import test_readouts186 as fixture


def reading(index, *, target=12, first=0, street="flop", overlay=True):
    data=fixture.frame(index, bet=target)
    data["boundary"]=("desktop","T","hand",street)
    data["table"]["pot.total"]["value"]=18+first+target
    data["seats"][0]["bet"]["value"]=first
    if overlay:
        data["display195"]=(first,)+(0,)*7+(target,)
    for key in ("pot.total","pot.collected"):
        data["table"][key].update(frame=data["frame"],source="frame",evidence=data["frame"])
    for row in data["seats"]:
        item=row["bet"]
        item.update(frame=data["frame"],source="frame",evidence=data["frame"])
        if overlay:
            item.update(status="unknown",value=None)
    return data


class Jumps203(TestCase):
    def setUp(self):
        tmp=fixture.Readouts186()
        tmp.setUp()
        self.view=tmp.v
        self.view.enable187(clock=lambda:self.now)
        self.h=self.view.history187
        self.show(reading(1,overlay=False))

    def show(self,data):
        before=deepcopy(data)
        self.now=data["capture_ns"]+1000
        fixture.display(self.view,data)
        self.assertEqual(before,data)

    def bet(self,seat):
        return self.view.values[self.view.seat_order.index(seat)][1].get()

    def test_redistribution_delays_two_seats_not_the_others(self):
        self.show(reading(2,target=0,first=12))
        self.assertEqual((self.bet(1),self.bet(9)),("0","12"))
        self.assertTrue({(1,"bet"),(9,"bet")} <= self.h.grey)
        self.assertNotIn((2,"bet"),self.h.grey)
        self.assertIsNone(self.view.stable.accepted[9,"bet"]["value"])
        self.show(reading(2,target=0,first=12))
        self.assertEqual(self.bet(9),"12")
        self.show(reading(3,target=0,first=12))
        self.assertEqual((self.bet(1),self.bet(9)),("12（核）","0"))
        self.assertNotIn((9,"bet"),self.h.grey)

    def test_no_false_zero_or_timeout_extension_on_transient_drop(self):
        self.show(reading(2,target=0,first=12))
        self.show(reading(3,target=12))
        self.assertEqual(self.bet(9),"12（核）")
        self.assertFalse(self.h.pending203)
        self.view.expire187(2_300_000_000)
        self.assertEqual(self.bet(9),"—")

    def test_normal_raise_and_new_street_are_immediate(self):
        self.show(reading(2,target=60))
        self.assertEqual(self.bet(9),"60（核）")
        self.show(reading(3,target=0,first=12,street="turn"))
        self.assertEqual(self.bet(9),"0")
        self.assertFalse(self.h.pending203)

    def test_gap_cannot_be_a_second_vote_or_renew_old_caption(self):
        self.show(reading(2,target=6,first=6))
        blank=reading(3,target=6,first=6)
        blank.pop("display195")
        self.show(blank)
        self.show(reading(4,target=6,first=6))
        self.assertEqual(self.bet(9),"12")
        self.view.expire187(2_100_000_000)
        self.assertEqual(self.bet(9),"—")
