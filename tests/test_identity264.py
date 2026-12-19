"""Late identity checks cannot create players or turn a guess into a trusted name."""
from contextlib import nullcontext
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from poker_ai_pro.offline_review import identity264 as audit


class Identity264(TestCase):
    def setUp(self):
        rng=np.random.default_rng(264)
        self.room,self.pic,self.name=tuple(
            rng.integers(0,255,shape,dtype=np.uint8) for shape in ((15,41),(64,64,3),(20,135)))
        self.base=(self.room,self.pic,self.name)
        self.frames={}
        self.times=[i*100_000_000 for i in range(80)]
        self.rows=[(t,[dict(manual=False,name=None,raw=None)]) for t in self.times]
        self.label="准确姓名ik"
        self.directory={self.label:"正式名"}
        self.note=dict(manual={},known={},basis="unconfirmed",
                       ocr={self.label:{str(i):[40,60.,False] for i in (0,5,10)}})
        self.enterContext(patch.object(audit,"_read",side_effect=lambda v,n:nullcontext(lambda i:i)))
        self.enterContext(patch.object(audit,"_crop",side_effect=lambda i,s:self.frames.get(i,self.base)))

    def attempt(self,score=90,name=None,votes=5):
        def read(samples,*args):
            return [(s,i,name or self.label,score,score,False) for s,i,_ in samples[:votes]]
        return audit._rescue(Path("main.mp4"),{}, {},self.rows,self.times,1,0,40,
                             self.note,self.directory,read)

    def manual(self,index=46,name=None):
        self.rows[index][1][0].update(manual=True,name=name or self.label)

    def test_repeated_exact_in_hand_only(self):
        label,proof=self.attempt()
        self.assertEqual(label,self.label)
        self.assertEqual(proof["frames"],[2,6,10,18,36])
        self.assertNotIn("anchor",proof)
        self.assertIsNone(self.attempt(name=self.label.upper()))
        self.assertIsNone(self.attempt(votes=1))
        self.assertIsNone(self.attempt(score=69))

    def test_primary_interval_cannot_consume_whole_review_identity(self):
        from poker_ai_pro.offline_review import roster262
        state=dict(sealed=True,total=80,video_sha256="v",frames_sha256="f")
        def resolve(group):
            return roster262.resolve_hand(Path("main.mp4"),state,group,Path("history.sqlite"),[1])
        self.enterContext(patch.object(roster262,"_inputs",return_value=(self.rows,self.times)))
        self.enterContext(patch.object(roster262,"_directory",return_value=self.directory))
        self.enterContext(patch.object(roster262,"_native",return_value=[]))
        with patch.object(audit,"_rescue",return_value=self.attempt()) as rescue:
            interval=dict(start=0,end=40)
            self.assertEqual(resolve(interval)["status"],"pending")
            self.assertEqual(resolve(dict(interval,parts=[]))["status"],"pending")
            rescue.assert_not_called()
            self.assertEqual(resolve(dict(interval,parts=[dict(id=1)]))["status"],"verified")
            rescue.assert_called_once()

    def test_competing_names_and_duplicates_are_vetoes(self):
        self.directory["另一个人"]="另一个人"
        self.note["ocr"]["另一个人"]={"12":[95,95,False]}
        self.assertIsNone(self.attempt())
        del self.note["ocr"]["另一个人"]
        result=dict(names={2:"正式名"},canonical={2:"正式名"},missing=[1],
                    evidence={1:self.note},status="pending")
        with patch.object(audit,"_rescue",return_value=self.attempt()):
            audit.supplement(Path("main.mp4"),{"sealed":True},{},self.rows,self.times,0,40,
                             result,self.directory,None)
        self.assertEqual(result["missing"],[1])
        self.assertEqual(result["status"],"pending")

    def test_adjacent_anchor_keeps_local_evidence_separate(self):
        self.manual()
        label,proof=self.attempt(score=20)
        self.assertEqual(label,self.label)
        self.assertEqual(proof["anchor"],46)
        self.assertEqual(proof["verified_interval"],[30,46])
        self.assertTrue(all(0<=i<=40 for i in proof["frames"]))
        self.assertIsNone(self.attempt(score=20,votes=1))
        self.manual(43,"别的玩家")
        self.assertIsNone(self.attempt(score=20))

    def test_intervening_gap_or_changed_pixels_cancel_anchor(self):
        self.manual()
        for change in (None,(255-self.room,self.pic,self.name),
                       (self.room,255-self.pic,self.name),(self.room,self.pic,255-self.name)):
            self.frames[42]=change
            self.assertIsNone(self.attempt(score=20))
        self.frames.clear()
        for i in range(43,len(self.times)):
            self.times[i]+=1_000_000_000
        self.assertIsNone(self.attempt(score=20))

    def test_no_duplicate_physical_vote_no_timing_gap(self):
        self.assertIsNone(audit._repeat([(1,3,self.label,90,90,False)]*5))
        self.assertIsNone(audit._repeat([(1,i,self.label,90,90,False) for i in range(4)]
                                         +[(1,9,self.label.upper(),90,90,False)]))
        self.times[8]=self.times[7]
        self.assertIsNone(self.attempt())

    def test_continuous_clock_and_evidence_mismatch(self):
        source=Path("main.mp4")
        state=dict(video_sha256="a",frames_sha256="b")
        idx=[2,6,10]
        crops={i:self.base for i in idx}
        def match(clocks):
            with patch.object(audit.continuous176,"verify",return_value={"sealed":True}), \
                    patch.object(audit.continuous176,"rows",return_value=clocks):
                return audit._companion(source,state,{},1,self.times,idx,crops,self.label,
                    lambda samples,*args:[(s,i,self.label,90,90,False) for s,i,q in samples])
        rows=[(t,i,"mss",(1,1,10,10)) for i,t in enumerate(self.times)]
        self.assertEqual(match(rows),idx)
        self.assertEqual(match(rows[:5]+rows[6:]),[])
        self.frames[6]=(self.room,255-self.pic,self.name)
        with self.assertRaises(ValueError):
            match(rows)

