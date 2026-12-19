"""Use panel identity corrections for active opponent models only."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from threading import Event

from poker_ai_pro.live_g54 import LiveG54, _panel_profiles216
from poker_ai_pro.state import TableState
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from tests.test_advice184 import model


def player(pid, name="display"):
    return NS(name=name, player=pid, status="pending")


class Profiles216(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"audit.jsonl"
        self.engine=LiveG54(self.path.with_suffix(".sqlite"),"3/6","standard")

    def result(self, pid=8, other=None, name="display", no_samples=False):
        bets=(0,)*7+(6,3)
        state=TableState(1,"ok",hand_id="one",street="preflop",dealer=1,
                         hero_cards=("Ac","Jc"),visible_cards=(),pot=18,
                         seats=(True,)+(False,)*6+(True,True),contributions=bets,
                         stacks=(997,)+(None,)*6+(991,994),hero_to_act=True)
        tracker=NS(collected={"preflop":9},balanced={"preflop":(bets,())})
        identities=(player(None,None),)*7+(player(pid,name),player(other))
        profiles={p:dict(status="NO_MATCHING_GAME" if no_samples else "PASSED_TO_ENGINE",
                         opportunities=(),modeled_reveals=()) for p in (pid,other) if p}
        with patch("poker_ai_pro.live_g54.history_by_id",return_value=profiles):
            r=self.engine.evaluate(state, tracker=tracker, route=(),positions={1:"BTN",8:"BB",9:"SB"},
                identities=identities,source="a"*64,frame=0,log_path=self.path,scope="session")
        self.assertEqual(r["ledger_status"],"READY")
        return r

    def test_duplicate_uses_generic_without_removing_seats(self):
        r=self.result(9,9)["input_snapshot"]["replay"]
        self.assertEqual(r["panel_ids216"],{"8":9,"9":9})
        self.assertEqual(r["reviewed_player_ids"],{})
        self.assertEqual(r["participants215"]["contenders"],[1,8,9])

    def test_folded_duplicate_cannot_remove_active_history(self):
        lineup,conflicts,folded,audit=_panel_profiles216(
            [player(None,None), player(25), player(25)],{1,2,3},[NS(kind="fold",seat=3)])
        self.assertEqual(set(lineup),{2})
        self.assertEqual((conflicts,folded,audit),(set(),{3},{"2":25,"3":25}))

    def test_missing_profiles_share_generic_model(self):
        with closing(TrainingAdvice(evaluate_tree=lambda *a,**kw:model())) as controller:
            controller.update(self.result(4,no_samples=True))
            job=controller.job
            self.assertIsNotNone(job)
            controller.update(self.result(6,no_samples=True))
            controller.update(self.result(None,name=None))
            self.assertIs(job,controller.job)

    def test_only_live_change_invalidates_pending_result(self):
        entered,release=Event(),Event()
        used=[]
        def engine(record,**kw):
            pid=record["input_snapshot"]["replay"]["reviewed_player_ids"]["8"]
            used.append(pid)
            if pid==8:
                entered.set()
                release.wait(4)
            return model()
        with closing(TrainingAdvice(evaluate_tree=engine)) as controller:
            try:
                controller.update(self.result())
                pending=controller.job
                self.assertTrue(entered.wait(2))
                controller.update(self.result(name="manual alias"))
                self.assertIs(controller.job,pending)
                controller.update(self.result(11))
                self.assertIsNot(controller.job,pending)
                release.set()
                controller.job.result(timeout=5)
                self.assertEqual(used,[8,11])
                self.assertEqual(controller.job_replay["reviewed_player_ids"],{"8":11})
            finally:
                release.set()
