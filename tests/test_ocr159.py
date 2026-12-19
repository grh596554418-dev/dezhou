import unittest
from unittest.mock import patch, Mock

import numpy as np
import pytesseract

from poker_ai_pro.offline_review import ocr159


OPTIONS=dict(config="--psm 6 -c tessedit_char_whitelist=0123456789", timeout=2)


class OCR(unittest.TestCase):
    def test_main_never_installed(self):
        original = pytesseract.image_to_data
        with patch.object(ocr159.multiprocessing,"parent_process",return_value=None):
            with self.assertRaises(RuntimeError):
                ocr159.install()
        self.assertIs(pytesseract.image_to_data,original)
        self.assertFalse(ocr159.stats()["enabled"])

    @patch.object(ocr159,"_runtime",return_value="A")
    def test_every_byte_configuration_and_independent_results(self,runtime):
        memo = ocr159._Memo()
        fn = Mock(side_effect=lambda *a,**k: {"text":["09"],"conf":[80]})
        run = memo.wrap("image_to_data",fn)
        image = np.zeros((5,4),np.uint8)
        options = dict(OPTIONS,output_type="dict")
        run(image,**options)["text"].clear()
        self.assertEqual(run(image.copy(),**options)["text"],["09"])
        image[-1,-1]=1
        run(image,**options)
        run(image.reshape(4,5),**options)
        run(image.view(np.int8),**options)
        run(image,**dict(options,timeout=1))
        run(image,**dict(options,config=OPTIONS["config"].replace("6 ","7 ")))
        runtime.return_value="B"
        run(image,**options)
        self.assertEqual((fn.call_count,memo.hits),(7,1))

    @patch.object(ocr159,"_runtime",return_value="A")
    def test_failures_propagate_and_lru_bounds(self,runtime):
        image = np.zeros((2,4),np.uint8)
        memo = ocr159._Memo(capacity=1)
        run = memo.wrap("image_to_string",Mock(side_effect=[RuntimeError("timeout"),"12","13","12"]))
        with self.assertRaisesRegex(RuntimeError,"timeout"):
            run(image,**OPTIONS)
        with patch.object(ocr159,"_worker",memo):
            with self.assertRaisesRegex(RuntimeError,"serially"):
                ocr159.check()
        self.assertEqual(len(memo.data),0)
        self.assertEqual(run(image,**OPTIONS),"12")
        self.assertEqual(run(image,**OPTIONS),"12")
        self.assertEqual(run(image+1,**OPTIONS),"13")
        self.assertEqual(run(image,**OPTIONS),"12")
        self.assertEqual((memo.hits,memo.failures,len(memo.data)),(1,1,1))
        tiny = ocr159._Memo(limit=64)
        tiny.wrap("image_to_string",Mock(return_value="0"*70))(image,**OPTIONS)
        self.assertEqual(tiny.used,0)

