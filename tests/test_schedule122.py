from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from poker_ai_pro import schedule122 as s


class Schedule122(TestCase):
    def test_deadline_admission(self):
        clock = [0]
        def work(i):
            clock[0] += .6
            return i*i
        with patch.object(s,"monotonic",side_effect=lambda:clock[0]):
            r = s.run(range(10),work,seconds=1)
        self.assertEqual((r["results"],r["reason"]),([0,1],"time_budget"))
        self.assertAlmostEqual(r["overrun"],.2)

    def test_windows_spawn_returns_index_order(self):
        r = s.run([-5,-3,8],abs,workers=2,seconds=20)
        self.assertEqual((r["reason"],r["results"]),("exhausted",[5,3,8]))

    def test_stop_and_interrupt(self):
        with TemporaryDirectory() as tmp:
            stop = Path(tmp)/"stop"
            r = s.run(range(5),abs,stop_file=stop,progress=lambda *_:stop.touch())
            self.assertEqual((r["reason"],r["completed"]),("stop_file",1))
            self.assertEqual(s.run([],abs,stop_file=stop)["submitted"],0)
        def cancel(*args):
            raise KeyboardInterrupt
        self.assertEqual(s.run(range(5),abs,progress=cancel)["reason"],"interrupted")
        with self.assertRaises(ValueError):
            s.run([],abs,workers=3)
        with self.assertRaises(ValueError):
            s.run([],abs,seconds=float("nan"))

    def test_training_conservation(self):
        q = s._block((400,16))
        self.assertEqual(sum(q["net"]),-q["rake"])
