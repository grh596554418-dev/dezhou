"""Public-prefix reconstruction, paired uncertainty and checksummed offline archiving."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115 as batch, console120, deep255, drills254, dynamic167
from poker_ai_pro import review255 as review, training121


def synthetic(first,second):
    choices={("CHECK",0):[],("BET",6):[]}
    rows=[dict(id=i+1,weight=1,outcomes=[[0,0,"no_response"],[x,0,"fold"]])
          for i,x in enumerate(first+second)]
    initial=deep255._stats(choices,rows[:len(first)])
    result=deep255._stats(choices,rows)
    return dict(result,initial=initial,draws=rows,initial_samples=len(first),move=["CHECK",0],
                stable=initial["leader"] is not None and initial["leader"]==result["leader"])


class Review255(TestCase):
    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root=Path(root.name)

    def test_both_looks_and_paired_orientation(self):
        values=[5,6]*20
        raw=synthetic(values,values)
        report=review.summarize(raw)
        self.assertEqual(report["winner"],["BET",6])
        row=report["versus_actual"][0]
        self.assertEqual(row["final"]["delta"],5.5)
        self.assertGreater(row["final"]["interval"][0],0)
        self.assertEqual(row["conclusion"],"higher")
        raw["draws"][0]["outcomes"][1][0]+=2
        with self.assertRaises(ValueError):
            review.summarize(raw)

    def test_reject_ranking_tiny_zero_wide_or_sign_flip(self):
        for a,b in (([1,2]*5,[1,2]*5),([4]*40,[4]*40),([-3,3]*20,[-3,3]*20),
                    ([1,2]*20,[-15,-14]*20)):
            report=review.summarize(synthetic(a,b))
            self.assertIsNone(report["winner"])
            self.assertEqual(report["versus_actual"][0]["conclusion"],"unresolved")

    def test_case_and_generated_cli_read_only_replay(self):
        item=drills254.run(root=self.root,kind="focused",scenario="river_value",samples=5)
        path=Path(item["directory"])/"case-000000.json"
        before=path.read_bytes()
        with redirect_stdout(StringIO()):
            out=console120.execute(console120.parser().parse_args([
                "deep-review",str(path),"--root",str(self.root),"--samples","4"]))
            self.assertEqual(console120.main(["deep-replay",out["report_path"]]),0)
            self.assertEqual(console120.main(["deep-review","--scenario","open","--normal",
                 "--root",str(self.root),"--samples","3","--baseline-samples","5"]),0)
        self.assertFalse(out["summary"]["include_in_profit"])
        self.assertEqual(before,path.read_bytes())
        self.assertEqual(out["analysis"]["samples"],8)
        self.assertIsNone(out["summary"]["winner"])
        self.assertFalse((self.root/"reports").exists())
        damaged=self.root/"changed"
        damaged.mkdir()
        report=Path(out["report_path"])
        changed=batch.read(report)
        changed["analysis"]["draws"][0]["sha256"]="changed"
        batch.publish(damaged/"review.json",changed)
        batch.publish(damaged/"source.json",batch.read(report.parent/"source.json"))
        with self.assertRaisesRegex(ValueError,"实际重算结果"):
            review.replay(damaged)
        with patch.object(review,"_rules",return_value="other"):
            with self.assertRaisesRegex(ValueError,"源码指纹变化"):
                review.replay(report)
        altered=self.root/"altered"
        altered.mkdir()
        batch.publish(altered/"review.json",batch.read(report))
        batch.publish(altered/"source.json",dict(batch.read(report.parent/"source.json"),changed=True))
        with self.assertRaisesRegex(ValueError,"复盘输入变化"):
            review.replay(altered)

    def test_V251_static_and_dynamic(self):
        cfg=dict(mode="train",seat=1,seed=5,hands=1,bb=6,pools=[["balanced"]],samples=5)
        game=training121._game(cfg,"baseline",0,0,None)
        slots={s:"p"+str(s) for s in range(1,7)}
        state=dynamic167.Round(list(slots.values()),["p2"],[],6)
        _,dynamic=dynamic167.simulate(3,slots,state,1,engine=True,samples=5)
        for key,row,log in (("data",game,"log"),("game",dynamic,"engine")):
            path=self.root/(key+".json")
            batch.publish(path,{key:row})
            result=review.run(path,root=self.root,samples=3)
            self.assertEqual(result["analysis"]["input_sha256"],row[log][0]["input_sha256"])
            with self.assertRaises(ValueError):
                review.run(path,root=self.root,samples=3,decision=99)
            with patch.object(deep255,"solve",side_effect=AssertionError("already complete")):
                self.assertEqual(review.run(path,root=self.root,samples=3),result)

    def test_pause_never_commits_partial(self):
        with self.assertRaises(TimeoutError):
            review.run(root=self.root,scenario="open",samples=5,baseline_samples=5,
                       should_stop=lambda:True)
        self.assertFalse(list(self.root.rglob("review.json")))
