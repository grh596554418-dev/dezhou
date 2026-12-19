from contextlib import redirect_stdout,redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115 as batch, console120 as cli,console121


class Console121(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)/"离线 记录"
        home=patch.object(batch,"home",return_value=self.root)
        home.start()
        self.addCleanup(home.stop)

    def invoke(self,*args,code=0):
        stream=StringIO()
        with redirect_stdout(stream),redirect_stderr(stream):
            status=cli.main(list(args))
        self.assertEqual(status,code,stream.getvalue())
        return stream.getvalue()

    def path(self,mode):
        return str(next((self.root/"engine121"/"reports").glob("*-"+mode+"-*.json")))

    def test_menu_separation_and_auto_defaults(self):
        with patch("builtins.input",side_effect=["9"]+[""]*7+["0"]),patch.object(console121,"execute") as call:
            text=self.invoke()
        opts=call.call_args.args[0]
        self.assertIn("1 批量对弈",text)
        self.assertIn("8 小型全流程自测",text)
        self.assertIn("9 正式对局",text)
        self.assertIn("12 正式报告详情",text)
        self.assertEqual((opts.hands,opts.samples,opts.recipe,opts.seat),(9,None,"baseline",1))
        with patch("builtins.input",side_effect=["2"]+[""]*6):
            opts=cli.parser().parse_args(console121.prompt("engine"))
        self.assertTrue(opts.squid)
        self.assertEqual(opts.hands,1)

    def test_verified_real_decisions_report_and_checkpoint_reuse(self):
        args=("engine","--hands","1","--samples","5","--recipe","wide")
        self.assertIn("校验 通过",self.invoke(*args))
        result=batch.read(self.path("run"))
        self.assertEqual(result["recipe"],"wide")
        self.assertEqual(result["actual_hands"],1)
        self.assertGreater(result["decisions"],0)
        with patch("poker_ai_pro.engine121.policy",side_effect=AssertionError("recomputed")):
            self.invoke(*args)
        text=self.invoke("engine-report",self.path("run"),"--unit","1","--limit","0")
        for phrase in ("手牌","建议","可信度","合计EV","策略权重","直接跟注价格"):
            self.assertIn(phrase,text)
        self.assertFalse((self.root/"reports").exists())
        self.assertIn("记录编号",self.invoke("engine-report",self.path("run"),"--unit","2",code=1))

    def test_search_holdout_and_seed_collision(self):
        self.assertIn("尚未独立验证",self.invoke("engine-search","--samples","5","--hands","1"))
        path=self.path("search")
        self.assertIn("种子区间冲突",self.invoke("engine-evaluate",path,"--seed","121",code=1))
        self.assertIn("未通过",self.invoke("engine-evaluate",path))
        row=batch.read(self.path("evaluate"))
        self.assertFalse(row["accepted"])
        self.assertIn("fixed_precision",row["reasons"])
        self.assertIn("insufficient_training",row["reasons"])
        self.assertEqual(row["seed"],10124)

    def test_partial_squid_round_and_report_type_safety(self):
        self.invoke("engine","--squid","--max-hands","1","--samples","5")
        row=batch.read(self.path("run"))
        self.assertEqual(row["incomplete"],1)
        self.assertIsNone(row["mean_bb"])
        self.assertIn("搜索报告",self.invoke("engine-evaluate",self.path("run"),code=1))
        foreign=self.root/"other.json"
        batch.publish(foreign,{"mode":"run","schema":120})
        self.assertIn("轻量模拟",self.invoke("engine-report",str(foreign),code=1))
