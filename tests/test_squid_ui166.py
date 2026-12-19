import os
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from unittest import TestCase, skipUnless
from unittest.mock import patch

from poker_ai_pro.offline_review import panel, squid_ui166 as ui
from tests import test_dynamic164 as examples


class Summary166(TestCase):
    def test_unverified_and_away_identity(self):
        f = examples.DynamicEvidence()
        f.setUp()
        self.assertIn("待核实", ui.overview(f.d, True))
        f.pair(1,9,(2,9))
        f.pair(2,8,(2,),6)
        self.assertIn("累计 9人", ui.overview(f.d,True))
        self.assertIn("待核", ui.overview(f.d,False))
        directory = Namespace(players={9:("甲",5)})
        self.assertIn("原 2 号位  ·  甲  ·  已持鱼", ui.history(f.d,directory))
        f.frame(2,8,(2,),6,unknown=(2,))
        self.assertNotIn("已核实", ui.overview(f.d,True))


@skipUnless(os.environ.get("POKER_TEST_TK") == "1", "Tk desktop")
class Widgets166(TestCase):
    def view(self, game="classic-squid"):
        root = tk.Tk()
        root.withdraw()
        args = Namespace(demo=True,ldplayer=True,ldplayer_training=True,blinds="3/6",game=game)
        with patch.object(panel, "source_frames", return_value=(i for i in ())):
            p = panel.Panel(root,args,None,None)
        self.addCleanup(p.close)
        self.addCleanup(root.update_idletasks)
        root.update_idletasks()
        return p

    def test_standard_not_installed(self):
        self.assertIsNone(self.view("standard").squid_bar)

    def setup_form(self):
        p = self.view()
        f = examples.DynamicEvidence()
        f.setUp()
        f.d = p.tracker.dynamic164
        f.ids.occupant_generation = p.identities.occupant_generation
        f.pair(1,8,(8,),6,opening=False)
        p.playing = True
        p.review_input = f.o,f.st,0,(834,1478)
        bar = p.squid_bar
        timer = patch.object(ui, "perf_counter_ns", return_value=f.o.capture_ns+1)
        now = timer.start()
        self.addCleanup(timer.stop)
        bar.button.invoke()
        bar.window.withdraw()
        p.root.update_idletasks()
        return p, f, bar, now

    def test_correction_expiry_and_seat_mapping(self):
        p,f,bar,now = self.setup_form()
        self.assertEqual(bar.options[8].get(), "有")
        self.assertEqual(bar.options[9].get(), "—")
        bar.away[0].insert(0,"1")
        bar.away[0].delete(1,"end")
        bar.reason.insert(0,"核对原始录像")
        now.return_value += 2_000_000_000
        bar.commit_button.invoke()
        self.assertIsNone(f.d.ledger.current)
        now.return_value = f.o.capture_ns+1
        bar.commit_button.invoke()
        self.assertEqual(f.d.ledger.current.total,8)
        self.assertIsNone(p.review_input)
        self.assertIn("人工核对", bar.log.get("1.0","end"))

    def test_narrow_layout_and_oversized_input(self):
        p, f, bar, now = self.setup_form()
        bar.away[0].insert(0, "9"*400)
        bar.reason.insert(0, "测试人数防误填")
        bar.commit_button.invoke()
        self.assertIsNone(f.d.ledger.current)
        self.assertIn("人数", bar.notice.cget("text"))
        f.d.correct({8}, 1, 0, reason="核实离座")
        bar.refresh(True)
        label = ui.overview(f.d, True, compact=True)
        self.assertLess(bar._font.measure(label) + bar.button.winfo_reqwidth() + 40, 920)
        self.assertIn("赔付 48 BB", label)
        self.assertIn("288", bar.summary.cget("text"))

    def test_stale_form_rejected_then_save_and_restore(self):
        p,f,bar,now = self.setup_form()
        f.pair(2,8,(8,),6)
        p.review_input = f.o,f.st,1,(834,1478)
        now.return_value = f.o.capture_ns+1
        bar.reason.insert(0,"不允许跨手")
        bar.commit_button.invoke()
        self.assertIsNone(f.d.ledger.current)
        bar.load_button.invoke()
        bar.reason.insert(0,"重新核对")
        bar.commit_button.invoke()
        self.assertIsNotNone(f.d.ledger.current)
        with TemporaryDirectory() as folder:
            path = str(Path(folder)/"round.json")
            with patch.object(ui.filedialog,"asksaveasfilename",return_value=path):
                bar.save()
            f.d.reset()
            f.frame(3,8,(8,),6)
            p.review_input = f.o,f.st,2,(834,1478)
            now.return_value = f.o.capture_ns+1
            with patch.object(ui.filedialog,"askopenfilename",return_value=path), patch.object(
                    ui.messagebox,"askyesno",return_value=True):
                bar.restore()
            self.assertIsNotNone(f.d.ledger.current)
            self.assertIsNone(p.review_input)

