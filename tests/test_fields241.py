from contextlib import closing
from threading import Event
from unittest import TestCase

from poker_ai_pro.offline_review import fields241 as policy
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, _key_inputs217
from tests.test_advice184 import fixture, model


def panel():
    record = fixture()
    state, replay = (record["input_snapshot"][k] for k in ("state","replay"))
    replay.update(panel_ids216=True,action_reconciliation87={"status":"balanced"},
                  participants215=dict(hand_id=state["hand_id"],dealt=list(range(1,10)),
                                       folded=[2,4,5,6],contenders=[1,3,7,8,9]))
    return record,state,replay


class FieldPolicy241(TestCase):
    def test_core_failure_disowns_result_before_display(self):
        for key,value in (("hero_cards",None),("visible_cards",["2d"]),("actor",8),
                          ("dealer",None),("pot",0),("contributions",None),("stacks",None)):
            record,s,r = panel()
            entered,release = Event(),Event()
            def delayed(*args,_entered=entered,_release=release,**kwargs):
                _entered.set()
                _release.wait(10)
                return model()
            with self.subTest(field=key), closing(TrainingAdvice(evaluate_tree=delayed)) as ui:
                try:
                    ui.update(record)
                    self.assertTrue(entered.wait(5))
                    self.assertTrue(ui.pending)
                    self.assertTrue(ui.compatible221(record))
                    s[key] = value
                    self.assertFalse(ui.compatible221(record))
                    ui.update(record)
                    self.assertIsNone(ui.job)
                    self.assertEqual(ui.decision["status"],"verification_failed")
                    self.assertFalse(ui.decision["actions"])
                finally:
                    release.set()
        _,s,r = panel()
        r["action_reconciliation87"]["status"]="blocked"
        self.assertTrue(policy.core_issue(s,r))

    def test_history_note_for_active_opponents_only(self):
        _,s,r = panel()
        self.assertEqual(policy.generic(r),(3,9))
        self.assertIsNone(policy.core_issue(s,r))
        with closing(TrainingAdvice()) as ui:
            ui.rendered = model(),r
            ui.decision = dict(status="ready",source="simulation")
            self.assertIn("3、9 号位",ui.profile_text)
            self.assertIn("通用对手模型",ui.profile_text)

    def test_after_fold_plate_noise_ignored_but_paid_chips_still_bound(self):
        _,s,r = panel()
        before = _key_inputs217(s,r)[0]
        s["stacks"][1]=None
        s["seats"][1]=False
        s["hero.call_cost"]=999
        s["names"]=["edited"]*9
        self.assertIsNone(policy.core_issue(s,r))
        after = _key_inputs217(s,r)[0]
        for k in ("seats","stacks","contributions"):
            self.assertEqual(before[k],after[k])
        s["contributions"][1]=None
        self.assertTrue(policy.core_issue(s,r))
        self.assertEqual(policy.audit(r)["C"]["folded_seats"],[2,4,5,6])
