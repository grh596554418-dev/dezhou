from unittest import TestCase
from . import test_independent192 as fixture
from poker_ai_pro.offline_review.continuity197 import matching_canvas
from types import SimpleNamespace

class Continuity(TestCase):
    def test_only_exact_image_can_share_normalization(self):
        frame,canvas=object(),object()
        for owner,stamp,match in [(frame,11,True),(object(),11,False),(frame,12,False)]:
            p=SimpleNamespace(_canonical197=(owner,stamp,canvas))
            self.assertIs(matching_canvas(p,frame,11),canvas if match else frame)
            self.assertIs(matching_canvas(p,frame,11),frame)

    def test_animation_never_relabels_an_old_bet_as_new(self):
        t=fixture.Independent192()
        t.setUp()
        t.show(t.frame(1,"ok","first","preflop"))
        for i in (2,3,4):
            f=t.frame(i,"board_in_transition")
            t.show(f)
            self.assertEqual(t.seat(5)[1:4],["—","2415","无"])
            self.assertIn((5,"stack"),t.history.grey)
        t.show(t.frame(5))
        self.assertIn("6c Jh Ts",t.view.header_cells[1].get())
        self.assertEqual(t.seat(5)[1:4],["0","2415","无"])

    def test_new_session_mid_deal_does_not_publish_synthetic_zero(self):
        t=fixture.Independent192()
        t.setUp()
        t.show(t.frame(2,"board_in_transition"))
        self.assertEqual(t.seat(5)[1:4],["—","2415","无"])


    def test_motion_during_deal_is_not_a_room_switch(self):
        from . import test_control196 as c
        test=c.Control196()
        test.setUp()
        try:
            test.show(2,board_count=None)
            test.base.event(c.signal(3,changed=("board.count",),regions=("board.count","room"),board_count=3))
            self.assertEqual(test.base.row(9)[1:4], ("—","2415","无"))
            test.base.event(c.signal(4,3,reason="room_change"))
            self.assertEqual(test.base.row(9)[1:4], ("—","—","—"))
        finally:
            test.doCleanups()

    def test_recovery_requires_exact_same_hand_two_balanced_frames(self):
        from .test_readouts186 import frame
        from poker_ai_pro.offline_review.readouts import StableReadings
        from poker_ai_pro.offline_review.continuity197 import matching_recovery
        def full(i):
            v=frame(i)
            v["state_status"]="ok"
            for item in [*v["table"].values(),*(r[k] for r in v["seats"] for k in ("bet","stack"))]:
                item.update(source="frame",evidence=v["frame"])
            return v
        state=StableReadings()
        state.update(full(1),desktop=True)
        self.assertEqual(len(matching_recovery(state,full(2))),20)
        for v in (full(1),full(21),dict(full(2),money_conflict="pot")):
            self.assertFalse(matching_recovery(state,v))
        changed=full(2)
        changed["seats"][0]["stack"]["value"]+=1
        self.assertFalse(matching_recovery(state,changed))
