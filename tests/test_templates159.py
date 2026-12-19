from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from poker_ai_pro import h5_names
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import templates159 as cache


class Template159(TestCase):
    def test_byte_exact_template_changes_and_limits(self):
        m=cache.Memo(limit=12000)
        proxy=cache.Names(m)
        rng=np.random.default_rng(159)
        region=rng.integers(0,256,(26,102),np.uint8)
        template=region[5:18,17:84].copy()
        def read():
            value=proxy.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
            np.testing.assert_array_equal(value,cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED))
        read()
        read()
        self.assertEqual(m.hits,1)
        region[0,0]^=1
        read()
        template[0,0]^=1
        read()
        self.assertEqual((m.hits,m.misses),(1,3))
        self.assertLessEqual(m.used,m.limit)

    def test_occupancy_and_duplicates_recomputed_on_hits(self):
        memo=cache.Memo()
        image=np.zeros((984,556,3),np.uint8)
        template=np.random.default_rng(159).integers(0,256,(13,67),np.uint8)
        ink=np.zeros((26,102),np.uint8)
        ink[5:18,17:84]=template
        def read(two):
            fields={f"seat.{s}.occupied":Field(s==1 or s==2 and two,1) for s in range(1,10)}
            h5_names.read_names(image,"compact",Field,fields)
            return fields["seat.1.name"]
        with (patch.object(h5_names,"cv2",cache.Names(memo)),
              patch.object(h5_names,"name_ink",return_value=ink),
              patch.object(h5_names,"name_templates",return_value=[("synthetic",template)])):
            self.assertEqual(read(False).value,"synthetic")
            self.assertEqual(read(True).reason,"duplicate_nickname_match")
            self.assertEqual(read(False).value,"synthetic")
            self.assertEqual((memo.hits,memo.misses),(3,1))
