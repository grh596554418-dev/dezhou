from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import (archive250, base73, batch115 as batch, console120, dynamic167,
                          random124, sampling170, train135)


class Endurance257(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.options = dict(root=self.root,seconds=90,samples=8,db=None)

    def test_stop_and_resume_within_round(self):
        options = dict(self.options,mode="dynamic",scenario="full",hands=3)
        def interrupt(text):
            if "已核验" in text:
                raise KeyboardInterrupt
        before = train135.run(**options,progress=interrupt)
        self.assertEqual(before["actual_hands"],1)
        self.assertEqual(before["status"],"用户中断")
        path, = Path(before["directory"]).glob("unit-*/hand-*.json")
        stamp = path.stat().st_mtime_ns
        with patch.object(dynamic167,"simulate",wraps=dynamic167.simulate) as sim:
            result = train135.run(**options)
            self.assertEqual(sim.call_count,2)
            self.assertEqual(result["actual_hands"],3)
            self.assertEqual(result["rounds"],0)
            self.assertTrue(result["complete"])
            self.assertEqual(train135.run(**options)["actual_hands"],3)
            self.assertEqual(sim.call_count,2)
        self.assertEqual(path.stat().st_mtime_ns,stamp)

    def test_failed_attempt_does_not_meet_quota(self):
        original = random124._game
        def fail_first(*args):
            if call.call_count==1:
                raise ValueError("synthetic failure")
            return original(*args)
        with patch.object(random124,"_game",side_effect=fail_first) as call:
            result = train135.run(**self.options,mode="normal",hands=2)
        folder = Path(result["directory"])
        self.assertEqual((result["actual_hands"],result["failed"],call.call_count),(2,1,3))
        self.assertEqual(len(list(folder.glob("unit-*/hand-*.json"))),2)
        entries = [batch.read(p)["status"] for p in folder.glob("unit-*/attempts251/*.json")]
        self.assertCountEqual(entries,["failed","committed","committed"])
        self.assertEqual(batch.read(folder/"unit-000000000"/"result.json")["status"],"failed")

    def test_retry_budget_and_wrong_exception(self):
        seen = []
        options = dict(samples=8,seed=12)
        def solver(record,**opts):
            seen.append(opts)
            if len(seen)<3:
                raise ValueError("Joint range sampling budget exceeded")
            return dict(samples=8,baseline=dict(method="test",seed=opts["seed"]))
        def verified(q):
            return dict(),("CHECK",0)
        with patch.object(base73,"run",side_effect=solver):
            log = sampling170.review(None,{},options,verified)[3]
        self.assertEqual(len(log["retries257"]),2)
        self.assertEqual(len({x["seed"] for x in seen}),3)
        self.assertEqual([x["samples"] for x in seen],[8,8,8])
        self.assertEqual(log["final_seed257"],seen[-1]["seed"])
        with patch.object(base73,"run",side_effect=ValueError("other")) as call:
            with self.assertRaises(ValueError):
                sampling170.review(None,{},options,verified)
            self.assertEqual(call.call_count,1)

    def test_cycle_isolation_and_no_success_for_failure(self):
        original = train135._Center.cycle
        def first(center,folder):
            if folder.name=="cycle-000000":
                raise ValueError("Joint range sampling budget exceeded")
            return original(center,folder)
        with patch.object(train135._Center,"cycle",first):
            result = train135.run(**self.options,mode="normal",once=True)
        self.assertEqual((result["cycles"],result["failed_cycles"]),(1,1))
        folder = Path(result["directory"])
        self.assertTrue((folder/"cycle-000000"/"failed257.json").exists())
        self.assertFalse((folder/"cycle-000000"/"complete.json").exists())
        self.assertTrue((folder/"cycle-000001"/"complete.json").exists())

    def test_focused_and_exact_rounds(self):
        q = console120.parser().parse_args(["train","--hands","2","--mode","focused",
                                            "--scenario","3bet","--samples","8"])
        result = train135.run(**self.options,mode=q.mode,hands=q.hands,scenario=q.scenario)
        self.assertEqual(result["actual_hands"],2)
        files = list(Path(result["directory"]).glob("unit-*/hand-*.json"))
        self.assertEqual(len(files),2)
        for file in files:
            self.assertEqual(batch.read(file)["case"]["labels"]["scenario"],"3bet")
        from poker_ai_pro import scan256
        report = scan256.run(root=self.root,reviews=0)
        self.assertEqual(report["counts"]["focused"],2)
        self.assertEqual(report["groups"]["focused"]["decisions"],2)
        result = train135.run(**self.options,mode="dynamic",scenario="tail",rounds=1)
        self.assertEqual(result["rounds"],1)
        self.assertTrue(result["complete"])
        self.assertGreater(result["actual_hands"],0)
        self.assertIn("resources",result)
        with self.assertRaises(ValueError):
            train135.run(**self.options,mode="dynamic",scenario="stall",rounds=1)
