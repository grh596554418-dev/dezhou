from contextlib import redirect_stdout,redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115 as batch,console120 as cli


class Console120(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/"独立 训练"
        home=patch.object(batch,"home",return_value=self.root)
        home.start()
        self.addCleanup(home.stop)

    def call(self,*args,code=0):
        buf=StringIO()
        with redirect_stdout(buf),redirect_stderr(buf):
            result=cli.main(list(args))
        self.assertEqual(result,code,buf.getvalue())
        return buf.getvalue()

    def report(self,k):
        return str(next((self.root/"reports").glob("*-"+k+"-*.json")))

    def test_menu_and_smoke(self):
        with patch("builtins.input",side_effect=["8","0"]):
            self.assertIn("流程自测通过",self.call())
        self.assertIn("小样本",self.call("report",self.report("smoke")))
        self.assertFalse((self.root/"holdout119").exists())

    def test_batch_resume_leaks_and_existing_report_protection(self):
        flags=("batch","--hands","4","--workers","1","--batch-size","2")
        self.assertIn("已完成",self.call(*flags))
        path=next((self.root/"runs").iterdir())
        report=path/"report.json"
        saved=report.read_bytes()
        self.assertIn("已存在",self.call(*flags,code=1))
        self.assertIn("普通局",self.call("resume",str(path),"--workers","1"))
        self.assertEqual(report.read_bytes(),saved)
        self.assertIn("筛查线索",self.call("leaks",str(path),"--crosscheck","0"))
        self.assertIn("筹码",self.call("report",str(report)))

    def test_calibration_stays_offline(self):
        flags=("--hands","2","--workers","1")
        self.assertIn("候选编号",self.call("search",*flags))
        training=self.report("search")
        self.assertIn("未通过",self.call("evaluate",training,*flags))
        holdout=batch.read(self.report("evaluate"))["result"]
        self.assertFalse(holdout["accepted"])
        self.assertEqual(holdout["seed"],batch.read(training)["result"]["stop_seed"]+10000)
        self.assertIn("任务未完成",self.call("evaluate",training,*flags,"--seed","121",code=1))

    def test_duel_and_invalid_input(self):
        result=self.call("duel","--squid","--hands","2","--workers","1",
                         "--right",'{"style":"lag","bluff":0.15}')
        self.assertIn("完整配对",result)
        self.assertIn("BB/轮",self.call("report",self.report("duel")))
        self.assertIn("任务未完成",self.call("report",str(self.root/"missing"),code=1))
        self.assertIn("任务未完成",self.call("duel","--workers","0",code=1))

    def test_menu_lineups_numeric_names_mixed_and_default(self):
        with patch("builtins.input",side_effect=["1","","","","","2","1","0"]):
            self.assertIn("均衡、均衡",self.call())
        with patch("builtins.input",side_effect=["2","2"]):
            first=cli._lineup(120)
            second=cli._lineup(121)
        self.assertEqual(len(set(first+second)),10)
        self.assertEqual(first[1:],second[:-1])
        with patch("builtins.input",side_effect=["3","1，2，3，4，5 6 7 8 均衡"]):
            self.assertEqual(cli._lineup(1),["nit","tag","lag","loose_passive","station",
                                            "bluffer","trapper","short_stack","balanced"])
        with patch("builtins.input",side_effect=["3","1 2 3"]):
            with self.assertRaises(ValueError):
                cli._lineup(1)

    def test_menu_holdout_suggestion_override_timing_and_conflicts(self):
        flags=("--hands","2","--workers","1")
        training=self.call("search",*flags)
        self.assertIn("平均每组",training)
        self.assertIn("第 3 组",training)
        self.assertIn("95% 近似区间",training)
        with patch("builtins.input",side_effect=["6","1","900","2","1","0"]):
            text=self.call()
        self.assertIn("建议留出起点 10126",text)
        self.assertIn("平均每组",text)
        self.assertIn("种子 900 至 905",text)
        self.assertIn("实战收益",self.call("report",self.report("evaluate")))
        self.assertIn("种子区间冲突",self.call("evaluate",self.report("search"),*flags,
                                            "--seed","120",code=1))
