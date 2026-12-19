from unittest import TestCase
from pathlib import Path

from poker_ai_pro import batch115
from poker_ai_pro.offline_review import hands178 as h
from tests import test_recording82 as fixtures


def sample(i, cards=("2c","As"), **kwargs):
    return h.Frame(i*300000000,9,cards,None,"compact",False,72,21,(3,))._replace(**kwargs)


def part(i, **kwargs):
    return dict(dict(id=i+1, start=i,end=i, dealer=9, status="pending", terminal=[], board="",boundary=None), **kwargs)


class Grouping178(TestCase):
    def test_same_pair_never_certifies_actions(self):
        seq=[sample(0),sample(1),sample(11)]
        left,right=part(0),part(2,terminal=[2,3])
        groups=h.group_parts(seq,[left,right])
        self.assertEqual(len(groups),1)
        self.assertTrue(groups[0]["links"][0]["interrupted"])
        self.assertEqual(groups[0]["status"],"pending")
        self.assertEqual(groups[0]["parts"],[left,right])
        self.assertTrue(groups[0]["terminal_seen"])

    def test_boundaries_and_conflicts(self):
        for events in ([part(0,terminal=[0,1]),part(2)], [part(0),part(2,dealer=1)],
                       [part(0,board="As,4s,6d"),part(2,board="Kd,4s,6d")],
                       [part(0),part(2,boundary="room_changed")],
                       [part(0,status="verified"),part(2)]):
            self.assertEqual(len(h.group_parts([sample(i) for i in range(3)],events)),2)
        for mid in (sample(1,boundary=True),sample(1,dealer=5),
                    sample(1,cards=("8s","6h")),sample(1,layout="full")):
            self.assertEqual(len(h.group_parts([sample(0),mid,sample(2)],[part(0),part(2)])),2)

    def test_backs_need_continuous_preflop_context(self):
        first=sample(0,cards=())
        for second,expected in [(sample(1),1),(sample(1,folded=(7,)),2),
                                (sample(1,pot=60),2),(sample(10),2)]:
            self.assertEqual(len(h.group_parts([first,second],[part(0),part(1)])),expected)

    def test_real_writer_and_index_are_bound(self):
        case=fixtures.Recording82(methodName='test_unconfirmed_receipt_stays_pending')
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.record()
        result=case.process()
        index=result["hands178"]
        self.assertEqual((index["groups"],index["fragments"],index["pending_groups"]),(1,1,0))
        self.assertEqual(result["inserted"],1)
        file=Path(index["path"])
        data=batch115.read(file)
        self.assertEqual(data["role"],"review_index_only")
        self.assertEqual(data["hands"][0]["status"],"verified")
        self.assertIn("本场约 1 手",h.summary(index))
        self.assertEqual(case.process()["hands178"],index)
