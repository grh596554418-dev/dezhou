"""A closed Tk panel must not leave variables for worker-thread cyclic GC."""
from argparse import Namespace
import gc
import os
import tkinter as tk
from unittest import TestCase, skipUnless
from unittest.mock import patch
from weakref import ref

from poker_ai_pro.offline_review import panel


@skipUnless(os.environ.get("POKER_TEST_TK") == "1", "Tk desktop")
class Window168(TestCase):
    def check_lifetime(self, open_dialog):
        root = tk.Tk()
        root.withdraw()
        args = Namespace(demo=True, ldplayer=True, ldplayer_training=True,
                         blinds="3/6", game="classic-squid")
        with patch.object(panel, "source_frames", return_value=(i for i in ())):
            p = panel.Panel(root, args, None, None)
        bar = p.squid_bar
        pending = [ref(p), ref(bar), ref(p.recording_path), ref(p.readouts.head)]
        try:
            if open_dialog:
                for _ in range(2):
                    bar.button.invoke()
                    bar.window.withdraw()
                    root.update_idletasks()
                    self.assertFalse(bar.new.get())
                    bar.new.set(True)
                    variable, window = ref(bar.new), ref(bar.window)
                    bar.window.destroy()
                    self.assertIsNone(variable())
                    self.assertIsNone(window())
                    self.assertIsNone(bar.form_key)
                bar.button.invoke()
                bar.window.withdraw()
                pending.extend([ref(bar.new), ref(bar.window)])
        finally:
            p.close()
        return pending

    def test_idle_and_reopened_window_release_before_cyclic_gc(self):
        active = gc.isenabled()
        gc.disable()
        try:
            for dialog in (False, True):
                with self.subTest(dialog=dialog):
                    refs = self.check_lifetime(dialog)
                    self.assertTrue(all(r() is None for r in refs))
        finally:
            if active:
                gc.enable()

