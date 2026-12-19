"""Synthetic gates and disposable, real three-stage solver checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115 as batch, compare258 as c, engine121


def synthetic(n=270,sign=1):
    cfg=c._freeze("narrow","normal",n,6,None,128)
    def arm(value,policy):
        return dict(policy=policy,decision_ms=[300.],decision_ev=[10.],hands=1,net=value,chips=value,
                    transfer=0,rake=1,large_losses=0,max_loss_bb=max(0,-value/6),positions={},legal=True)
    rows=[]
    for i in range(n):
        chips=sign*(12+i%4)
        rows.append(dict(seed=500+i,mode="normal",split="test",position="SB",depth_bb=120,
                         style=cfg["styles"]["test"][i%3],complete=True,old=arm(0,"baseline"),
                         new=arm(chips,"narrow"),delta_bb=chips/6))
    return cfg,rows


class Compare258(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_same_policy_disjoint_freeze_and_reuse(self):
        args=dict(root=self.root,mode="normal",samples=5,pairs=1,candidate="baseline",study="control")
        result=c.run(**args)
        seen=set()
        styles=set()
        for split in c.SPLITS:
            plan=result["plan"][split]
            scope=set(range(plan["start"],plan["stop"]))
            self.assertFalse(scope & seen)
            seen.update(scope)
            opponents=set(result["config"]["styles"][split])
            self.assertFalse(styles & opponents)
            styles.update(opponents)
            self.assertEqual(result["results"][split]["modes"]["normal"]["mean_bb"],0)
        self.assertFalse(result["accepted"])
        self.assertFalse(result["auto_deploy"])
        with patch.object(engine121,"policy",side_effect=AssertionError("reused tests were solved again")):
            self.assertEqual(result,c.run(**args))
        with self.assertRaises(ValueError):
            c.run(**dict(args,candidate="wide"))
        self.assertEqual(len(list((self.root/"holdout119").glob("reservation-*.json"))),3)
        self.assertIn("不自动部署",Path(result["report_path"]).read_text(encoding="utf-8-sig"))

    def test_synthetic_thresholds(self):
        cfg,rows=synthetic()
        self.assertTrue(c.assess(rows,cfg,"test",500)["passed"])
        new=rows[0]["new"]
        for field,bad in (("decision_ms",[8000.01]),("large_losses",1),("max_loss_bb",25),("legal",False)):
            original=new[field]
            new[field]=bad
            self.assertFalse(c.assess(rows,cfg,"test",500)["passed"])
            new[field]=original
        for cfg,rows in (synthetic(269),synthetic(sign=-1),synthetic(sign=0)):
            self.assertFalse(c.assess(rows,cfg,"test",500)["passed"])
        rows[0]["seed"]+=1
        with self.assertRaises(ValueError):
            c.assess(rows,cfg,"test",500)

    def test_pause_reuse_reservations_and_reject_negative_control(self):
        args=dict(root=self.root,mode="normal",samples=5,pairs=1,candidate="always_fold")
        with self.assertRaises(TimeoutError):
            c.run(**args,should_stop=lambda:True)
        reserved=list((self.root/"holdout119").glob("reservation-*.json"))
        self.assertEqual(len(reserved),3)
        result=c.run(**args)
        self.assertFalse(result["accepted"])
        self.assertIn("劣化对照禁止通过",result["results"]["test"]["reasons"])
        self.assertEqual({batch.read(p)["start"] for p in reserved},
                         {plan["start"] for plan in result["plan"].values()})
        test=result["plan"]["test"]
        batch.publish(self.root/"holdout119"/"reservation-000000003.json",dict(test,identity="changed"))
        with self.assertRaises(ValueError):
            c.run(**args)
