from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import json,os,tkinter as tk
from unittest import TestCase,skipUnless
from unittest.mock import patch
from poker_ai_pro.offline_review import panel
from tests.test_unified69 import test_case as fixture

class Acceptance(TestCase):
    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","Tk desktop")
    def test_single_widget_and_expiry(self):
        root=tk.Tk()
        root.withdraw()
        args=Namespace(demo=True,ldplayer=True,ldplayer_training=True,blinds="3/6",game="classic-squid")
        with patch.object(panel,"source_frames",return_value=(x for x in ())):
            view=panel.Panel(root,args,None,None)
        try:
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/"decisions.jsonl"
                view.g54.strategy=object()
                view.training_result=fixture()
                view.show_training_frame(11,path,perf_counter_ns()+160_000_000)
                label=view.training_text.cget("text")
                self.assertIn("正式策略",label)
                self.assertNotIn("EV",label)
                self.assertNotIn("正式策略",view.header.cget("text"))
                self.assertIsNone(view.training_advice.job)
                root.after(300,root.quit)
                root.mainloop()
                self.assertIsNone(view.training_frame)
                self.assertNotIn("正式策略",view.training_text.cget("text"))
                self.assertEqual(json.loads(path.read_bytes())["decision"]["text"],label)
        finally:view.close()

