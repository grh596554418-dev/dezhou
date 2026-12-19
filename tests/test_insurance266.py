"""One vote per stamped payment, independent of the expected pot."""
import unittest
from unittest.mock import patch
import numpy as np

from poker_ai_pro.offline_review import insurance266 as ins


class Insurance266(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(205)
        self.faces=[rng.integers(0,255,(52,52,3),dtype=np.uint8) for _ in range(9)]
        self.portraits={i:self.faces for i in (1,3,5)}
        self.frames={}
        self.words={}
        self.times=[i*100_000_000 for i in range(48)]
        self.payment(12,54)

    def payment(self,start,amount,seat=5):
        for i in range(start-3,start+5):
            icon=self.faces[seat-1][10:31,12:42]
            self.frames[i]=(i>=start,None,icon)
            self.words[i]=(0,i,"已投保"+str(amount) if i>=start else "保险购买中",93,96,False)

    def read(self,seats=range(1,10)):
        with patch.object(ins,"_read_chips",side_effect=lambda rows:[self.words[i] for _,i,_ in rows]):
            return ins._payments(self.frames,self.portraits,self.times,seats)

    def test_multiple_confirmation_frames_are_one_charge(self):
        self.payment(32,73)
        result=self.read()
        self.assertEqual(result["seat"],5)
        self.assertEqual(result["premium"],127)
        self.assertEqual([r["amount"] for r in result["receipts"]],[54,73])
        self.assertEqual(result["frames"],[12,14,16,32,34,36])

    def test_request_alone_is_not_a_payment(self):
        self.frames={i:x for i,x in self.frames.items() if i<12}
        self.assertEqual(self.read(),{})

    def test_amount_or_order_conflicts_never_credit(self):
        for f,word in [(12,"已投保55"),(14,"已投保"),(16,"已投保0"),(11,"正在发牌")]:
            with self.subTest(word=word):
                old=self.words[f]
                self.words[f]=(0,f,word,96,97,False)
                with self.assertRaises(ValueError):
                    self.read()
                self.words[f]=old
        self.words[12]=(0,12,"已投保54",20,50,False)
        with self.assertRaises(ValueError):
            self.read()

    def test_unknown_or_changed_avatar_rejected(self):
        with self.assertRaises(ValueError):
            self.read([2,3])
        self.payment(32,23,seat=6)
        with self.assertRaises(ValueError):
            self.read()
        self.faces[0]=self.faces[4]
        with self.assertRaises(ValueError):
            self.read()

    def test_missing_frames_and_missing_time_rejected(self):
        self.times[16]=self.times[12]
        with self.assertRaises(ValueError):
            self.read()
        self.times[16]=16*100_000_000
        del self.frames[14]
        with self.assertRaises(ValueError):
            self.read()

    def test_last_column_glint_cannot_overflow_or_authorize(self):
        f=np.zeros((1478,834,3),np.uint8)
        f[836:848,393:400]=(0,190,240)
        f[836:848,460]=(0,190,240)
        self.assertFalse(ins._strip(f)[0])
        f[837:848,340:361]=200
        candidate,image,_=ins._strip(f)
        self.assertTrue(candidate)
        self.assertEqual(image.shape,(20,122))

    def test_timeline_and_wrong_source_fail_before_decode(self):
        state=dict(sealed=True,total=10,video_sha256="A",frames_sha256="B")
        g=dict(start=1,end=8)
        for times in ([0]*10,list(range(10))):
            with self.assertRaises(ValueError):
                ins.resolve(None,state,g,[dict(raw=dict(sha256="C"))],times,None,None,None,None,9)

