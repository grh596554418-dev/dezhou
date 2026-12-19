import numpy as np
from unittest import TestCase
from poker_ai_pro.h5_stacks import stack_boxes
from poker_ai_pro.redplate140 import covered,invalidate
from poker_ai_pro.state import StateTracker
from poker_ai_pro.observation import Field
from tests.test_state86 import action


def occluded(n):
    obs = action(n)
    roi = stack_boxes("compact")[5]
    frame = np.zeros((984,556,3),dtype=np.uint8)
    x,y,_,_ = roi
    frame[y:y+20,x+3:x+24] = (30,30,190)
    for key in ("stack","stack_candidate","stack_supplement"):
        obs.fields["seat.6."+key] = Field(86,.9)
    invalidate(frame,obs.fields)
    return obs


def visible(n,amount):
    obs = action(n)
    obs.fields["seat.6.stack"] = Field(amount,.9)
    return obs


class RedPlate140(TestCase):
    def test_first_confirmed_frame_covered_then_clear(self):
        t = StateTracker(require_table_id=False,ante=3,game="classic-squid")
        t.apply(visible(1,386))
        hidden = occluded(2)
        self.assertIsNone(t.apply(hidden).stacks[5])
        for key in ("stack","stack_candidate","stack_supplement"):
            self.assertIsNone(hidden.fields["seat.6."+key].value)
        for n in range(3,15):
            self.assertEqual(t.apply(visible(n,386)).status,"ok")

    def test_mask_does_not_clear_confirmed_veto_or_fill_a_stack(self):
        for wrong in (86,486):
            t = StateTracker(require_table_id=False,ante=3,game="classic-squid")
            for n in range(1,4):
                t.apply(visible(n,386))
            self.assertIsNone(t.apply(occluded(4)).stacks[5])
            self.assertEqual(t.apply(visible(5,wrong)).status,"amount_unconfirmed")

    def test_small_red_mark_and_border_are_not_a_card_back(self):
        roi = np.zeros((23,59,3),dtype=np.uint8)
        roi[5:9,21:27] = (20,30,220)
        roi[:,:9] = (20,30,220)
        self.assertFalse(covered(roi))
        self.assertFalse(covered(np.full_like(roi,190)))
