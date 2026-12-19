from pathlib import Path
import unittest
from unittest.mock import patch

from poker_ai_pro.offline_review import review182, session185
from tests import test_import183 as previous


class Session185(unittest.TestCase):
    def prepare(self, **kwargs):
        setup = previous.Import183()
        self.addCleanup(setup.doCleanups)
        return setup.prepare(**kwargs)

    def body(self, result):
        info=result["session185"]
        self.assertEqual(info["status"],"completed",info)
        path=Path(info["path"])
        body=path.read_text("utf-8-sig")
        self.assertNotIn(str(path.parent),body)
        self.assertNotIn("pending",body)
        return body

    def test_auto_report_retry_and_duplicate(self):
        case=self.prepare()
        result=case.process()
        text=self.body(result)
        self.assertIn("目标历史库新增 1 手",text)
        self.assertIn("库内编号 1",text)
        self.assertIn("行动与收池核验通过",text)
        retry=case.process()
        self.assertTrue(retry["reused"])
        self.assertEqual(retry["inserted"],0)
        self.assertEqual(self.body(retry),text)
        case.archive=case.root/"again.sqlite"
        text=self.body(case.process())
        self.assertIn("重复，未新增",text)
        self.assertIn("目标历史库新增 0 手",text)

    def test_name_block_explained(self):
        case=self.prepare(known=False)
        text=self.body(case.process())
        self.assertIn("座位身份未逐一绑定",text)
        self.assertIn("待审 1 组",text)
        self.assertEqual(case.hands(),0)

    def test_incomplete_receipt_and_isolated_copy(self):
        case=self.prepare(frames=11)
        text=self.body(case.process())
        self.assertIn("待审 1 组",text)
        self.assertIn("只复读了主录像",text)
        before=case.history.read_bytes()
        result=review182.recheck(case.video,case.root/"separate",case.history,workers=1)
        self.assertIn("只写入副本，正式库未变",self.body(result))
        self.assertTrue(result["session185"]["isolated"])
        self.assertEqual(before,case.history.read_bytes())

    def test_report_failure_cannot_trigger_another_insert(self):
        case=self.prepare()
        with patch.object(session185,"render",side_effect=OSError):
            result=case.process()
        self.assertEqual(result["session185"]["status"],"failed")
        self.assertEqual(result["inserted"],1)
        self.assertEqual(case.process()["inserted"],0)
        self.assertEqual(case.hands(),1)

    def test_unconfirmed_identity_list_and_repeated_net(self):
        from poker_ai_pro.replay_archive import ReplayArchive
        from poker_ai_pro import batch115
        save=ReplayArchive.save
        def record(self,*args,**kwargs):
            self.active["require_identity160"]=True
            return save(self,*args,**kwargs)
        case=self.prepare()
        seats=[2,3,7,8,9]
        with patch.object(ReplayArchive,"save",record),patch.object(
                ReplayArchive,"unconfirmed160",return_value=seats):
            result=case.process()
        data=batch115.read(result["import183"]["path"])
        self.assertEqual(data["groups"][0]["parts"][0]["unconfirmed_seats"],seats)
        self.assertIn("2、3、7、8、9 号",self.body(result))
        self.assertEqual(case.hands(),0)
        from types import SimpleNamespace
        review=dict(status="completed",mode="primary_only",scanned=3)
        secondary=dict(receipts=[dict(number=1,status="repeated",net=[27]+[None]*8)])
        marks=[SimpleNamespace(ns=i*350000000) for i in range(12)]
        _,text=session185.render(data,review,secondary,marks,True)
        self.assertIn("多帧净赢一致，1 号位 +27，仅供复核",text)
