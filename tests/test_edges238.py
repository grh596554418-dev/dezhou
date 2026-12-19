from pathlib import Path
from unittest import TestCase
import numpy as np
from poker_ai_pro.h5_stacks import stack_boxes
from poker_ai_pro.observation import Field
from poker_ai_pro.stack238 import check


class Edges238(TestCase):
    def test_stack_and_auxiliary_values_agree(self):
        examples = (
            ("1-403-4",9,969), ("3-1027-5",269,2694), ("5-2596-5",753,7539),
            ("21-19-4",786,5786), ("46-5570-5",438,4384), ("5-4167-6",2400,2400),
            ("18-1046-7",569,None), ("4-1951-6",406,None), ("20-167-6",191,None),
            ("38-1225-7",153,None), ("39-1690-5",719,None), ("39-1690-6",78,None),
            ("1-1088-5",247,None), ("38-3215-4",128,None))
        with np.load(Path(__file__).with_name("edges238.npz")) as crops:
            for name,old,expected in examples:
                with self.subTest(name=name):
                    source,_,seat = map(int,name.split("-"))
                    geometry = "full" if 20<=source<=39 else "compact"
                    x,y,right,bottom = stack_boxes(geometry)[seat-1]
                    frame = np.zeros((984,556,3),np.uint8)
                    frame[y-3:bottom+3,x:right] = crops[name]
                    fields = {f"seat.{seat}.stack{suffix}":Field(old,.9)
                              for suffix in ("","_candidate","_supplement")}
                    check(frame,geometry,fields)
                    self.assertEqual({f.value for f in fields.values()},{expected})
