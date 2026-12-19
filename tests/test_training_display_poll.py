from argparse import Namespace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import tkinter as tk
from unittest import TestCase,skipUnless
from unittest.mock import patch
from poker_ai_pro.offline_review import panel


class TrainingDisplayPollTest(TestCase):
    @skipUnless(os.environ.get("POKER_TEST_TK")=="1","requires Tk")
    def test_widget_poll_displays_without_another_frame_and_clears(self):
        root=tk.Tk()
        root.withdraw()
        args=Namespace(demo=True,ldplayer=True,ldplayer_training=True,blinds="3/6",game="classic-squid")
        with patch.object(panel,"source_frames",side_effect=lambda _: (x for x in ())):
            view=panel.Panel(root,args,None,None)
        calls=[]
        advice=view.training_advice
        def update(*args,**kwargs):
            calls.append(True)
            advice.key="turn"
            if len(calls)==1:
                return "pending"
            advice.rendered=True
            return "training EV"
        try:
            with TemporaryDirectory() as directory, patch.object(advice,"update",side_effect=update), \
                    patch.object(advice,"log_rendered") as log:
                view.training_frame=(10,Path(directory)/"log.jsonl",perf_counter_ns()+1_000_000_000)
                view.refresh_training()
                root.after(120,root.quit)
                root.mainloop()
                self.assertEqual(view.training_text.cget("text"),"training EV")
                self.assertEqual(log.call_args.args[1:],(10,"training EV"))
                view.clear_training()
                self.assertIsNone(view.training_poll)
                self.assertIsNone(view.training_frame)
                self.assertNotEqual(view.training_text.cget("text"),"training EV")
        finally:
            view.close()
