from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115, console120, dynamic167 as sim
from poker_ai_pro.round162 import Round


class SelfPlay167(TestCase):
    def test_real_sparse_blinds_and_streets(self):
        for bb in (4,6):
            for n in range(6,10):
                slots = {i:str(i) for i in [1,3,5,6,8,9,4,7,2][:n]}
                r = Round(slots.values(),bb=bb)
                d = sim._deal(7,slots,1,bb)
                self.assertEqual((d.sb_seat,d.bb_seat),(9,8))
                self.assertEqual(sum(d.forced), (n+3)*bb//2)
                cards = [c for pair in d.holes if pair for c in pair]+list(d.board)
                self.assertEqual(len(set(cards)),2*n+5)
                for i in set(range(1,10))-set(slots):
                    self.assertIsNone(d.holes[i-1])
                    self.assertEqual(d.forced[i-1],0)
                after,row = sim.simulate(7,slots,r,1)
                self.assertEqual(set(row["net"]),set(slots))
                self.assertEqual(sum(row["net"].values()),-row["rake"])
                self.assertTrue(all(e["seat"] in slots for e in row["actions"]))
                self.assertEqual(after.remaining,n-1-int(len(row["main_winners"])==1))

    def test_main_pot_split(self):
        row = sim.episode(89,"short",limit=1)["hands"][0]
        self.assertGreater(len(row["main_winners"]),1)
        self.assertEqual(row["awards"],[])

    def test_newcomer_and_replacement(self):
        rows = sim.episode(7,"join",limit=3)["hands"]
        self.assertEqual([h["total"] for h in rows],[6,7,8])
        self.assertEqual([len(h["seats"]) for h in rows],[7,8,9])
        rep = sim.episode(7,"replace")
        self.assertEqual(rep["hands"][1]["total"],9)
        self.assertEqual(rep["hands"][1]["seats"][2],"7/P10")
        self.assertEqual(rep["transfers"]["7/P2"],36)
        self.assertEqual(min(rep["transfers"].values()),-324)

    def test_return_and_absence(self):
        r = sim.episode(7,"return")["hands"]
        self.assertNotIn(2,r[1]["seats"])
        self.assertEqual(r[2]["seats"][2],"7/P2")
        self.assertIn("7/P2",r[2]["state"]["holders"])
        self.assertTrue(all(h["total"]==8 for h in r))
        a = sim.episode(7,"away")
        self.assertIn(a["loser"],a["last"]["away"])
        stalled = sim.episode(7,"stall")
        self.assertEqual(stalled["status"],"stalled")
        self.assertEqual(len(stalled["last"]["away"]),2)
        self.assertIsNone(stalled["transfers"])

    def test_late_starts_and_conservation(self):
        self.assertIn(sim.episode(7,"tail")["hands"][0]["remaining"],(1,2))
        for seed in range(6):
            unit = sim.episode(seed,"high")
            self.assertIn(unit["hands"][0]["total"],(9,10,11))
            self.assertTrue(all(sum(row["net"].values())==-row["rake"] for row in unit["hands"]))
            if unit["status"]=="settled":
                self.assertEqual(sum(unit["transfers"].values()),0)
            else:
                self.assertIsNone(unit["transfers"])

    def test_real_engine_checked_and_played(self):
        for n in (6,8,9):
            seats = {i:f"p{i}" for i in range(1,n+1)}
            state = Round([*seats.values(),"away"],["away"],["away"])
            _,row = sim.simulate(115,seats,state,1,engine=True,samples=12)
            self.assertTrue(row["engine"])
            self.assertEqual(len(row["engine"]),sum(x["seat"]==1 for x in row["actions"]))
            for note in row["engine"]:
                self.assertEqual(note["verified"],"verified")
                event=row["actions"][note["index"]]
                self.assertEqual((event["kind"],event["target"]),note["move"])
                self.assertTrue(all(r["squid_ev"] is not None for r in note["options"]))

    def test_no_uncertified_fallback(self):
        with patch("poker_ai_pro.verify81.verify",return_value=dict(status="rejected",reason="fixture")):
            with self.assertRaises(RuntimeError):
                sim.episode(7,"short",limit=1,engine=True,samples=12)

    def test_reports_replay_and_separation(self):
        with TemporaryDirectory() as root:
            a,b = [sim.run(rounds=9,limit=2,root=root) for _ in range(2)]
            self.assertEqual(a["streams"],b["streams"])
            ids = set()
            for phase in ("train","holdout"):
                paths = list((Path(a["directory"])/phase).glob("*.json"))
                self.assertEqual(len(paths),a["streams"][phase]["rounds"])
                for p in paths:
                    unit = batch115.read(p)
                    self.assertEqual(unit,batch115.read(Path(b["directory"])/phase/p.name))
                    self.assertNotIn(unit["seed"],ids)
                    ids.add(unit["seed"])
                    if unit["status"]!="settled":
                        self.assertIsNone(unit["transfers"])

    def test_original_menu(self):
        with patch("builtins.input",side_effect=["14","0"]), patch.object(sim,"prompt") as start:
            with redirect_stdout(StringIO()):
                self.assertEqual(console120._menu(),0)
            start.assert_called_once()
