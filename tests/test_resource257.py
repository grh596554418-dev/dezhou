"""No live panel, process manipulation or changes to global CPU settings."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import resource257 as resource, schedule122, train135


class Resource257(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_pacing_panel_transition_and_eta(self):
        clock=[0.]
        used=[0.]
        def pause(seconds):
            clock[0]+=seconds
        with patch.object(resource,"monotonic",side_effect=lambda:clock[0]),patch.object(
                resource,"process_time",side_effect=lambda:used[0]),patch.object(
                resource,"sleep",side_effect=pause),patch.object(resource,"panel_active",return_value=False) as panel:
            governor=resource.Budget(self.root,100,2,cpu_percent=50,min_free_mb=0)
            governor.begin(10)
            with governor.activate():
                clock[0]=used[0]=.5
                self.assertFalse(resource.checkpoint())
                self.assertAlmostEqual(clock[0],1.)
                status=governor.status(12,16)
                self.assertAlmostEqual(status["main_cpu_percent"],50.)
                self.assertAlmostEqual(status["target_remaining_seconds"],2.)
                panel.return_value=True
                governor.poll(force=True)
                self.assertEqual((governor.capacity,governor.percent),(1,30))
                panel.return_value=False
                governor.poll(force=True)
                self.assertEqual(governor.percent,50)
                self.assertTrue(governor.panel_seen)
            self.assertIsNone(resource.ACTIVE.get())

    def test_low_disk_and_memory_pause_then_resume(self):
        args=dict(root=self.root,mode="normal",once=True,samples=5,db=None,seconds=60)
        with patch.object(train135,"_probe",side_effect=AssertionError("should pause")):
            disk=train135.run(**args,min_free_mb=10**12)
            self.assertIn("磁盘",disk["status"])
            self.assertFalse(disk["complete"])
            with patch.object(resource,"memory_mb",return_value=96):
                memory=train135.run(**args,max_memory_mb=80)
            self.assertIn("内存",memory["status"])
            self.assertEqual(memory["resources"]["memory_mb"],96)
        with patch.object(resource,"panel_active",return_value=True),patch.object(
                schedule122,"ProcessPoolExecutor",side_effect=AssertionError("panel throttling")):
            result=train135.run(**args,workers=2)
        self.assertTrue(result["complete"])
        self.assertEqual(result["directory"],disk["directory"])
        self.assertEqual(result["resources"]["cpu_limit"],30)
        text=Path(result["summary"]).read_text(encoding="utf-8-sig")
        self.assertIn("检测到面板",text)
        self.assertIn("预算剩余",text)

    def test_scheduler_drains_and_checks_reduced_capacity(self):
        called=[]
        result=schedule122.run(range(5),abs,workers=1,seconds=2,
                    capacity=lambda:0 if len(called)==2 else 1,progress=lambda i,x:called.append(i))
        self.assertEqual((result["reason"],called),("resource_limit",[0,1]))
        budget=resource.Budget(self.root,monotonic()+10,2)
        jobs=[(abs,-i,self.root,budget.deadline,budget.settings) for i in range(3)]
        actual=schedule122.run(jobs,resource.worker,workers=2,seconds=10)
        self.assertEqual([r[1] for r in actual["results"]],[0,1,2])

    def test_limits_are_validated(self):
        for values in (dict(cpu_percent=101),dict(cpu_percent=0),dict(cpu_percent=True),
                       dict(min_free_mb=-1),dict(max_memory_mb=0)):
            with self.assertRaises(ValueError):
                resource.Budget(self.root,monotonic()+10,1,**values)
