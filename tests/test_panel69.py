"""Training mode renders through one widget. No display or simulator required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.offline_review import panel
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, WAITING


class UnifiedPanel(TestCase):
    def setUp(self):
        self.v = v = panel.Panel.__new__(panel.Panel)
        v.root, v.training_text, v.header, v.footer = Mock(), Mock(), Mock(), Mock()
        v.g54 = Mock(strategy=object(), history=None, profile_snapshot=None)
        v.training_advice = TrainingAdvice()
        self.addCleanup(v.training_advice.close)
        v.formal_timer = v.training_timer = v.training_poll = v.training_frame = None
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name)/"training.jsonl"
        self.frame = (12, self.log, perf_counter_ns()+2_000_000_000)
        v.training_result = dict(ledger_status="READY", selected_action="CALL", selected_amount=30,
            input_snapshot=dict(state=dict(hero_to_act=True,hand_id="h"),
                replay=dict(frame=12,hand_id="h",source_sha256="fixture",panel_route=[])),
            legal_actions=[dict(action_type="CALL",legality_status="VERIFIED",min_amount=30,max_amount=30,step=1)],
            final_decision=dict(decision_status="DECISION_READY",risk_status="FORMAL_ELIGIBLE",
                data_class="VERIFIED",strategy_quality="EXACT_SOLVER",recommended_action="CALL",
                recommended_amount=dict(target_amount=30)))

    def test_only_training_widget_gets_formal_action(self):
        v=self.v
        v.show_training_frame(*self.frame)
        v.training_text.configure.assert_called_once_with(text="正式策略 | 跟注到 30")
        self.assertIsNone(v.training_advice.job)
        v.header.configure.assert_not_called()
        self.assertEqual(json.loads(self.log.read_text(encoding="utf8"))["decision"]["source"],"formal")
        v.clear_training()
        v.training_text.configure.assert_called_with(text=WAITING)

    def test_missing_bundle_and_expired_result(self):
        v=self.v
        v.g54.strategy=None
        with patch.object(v.training_advice,"update",return_value="pending") as update:
            v.show_training_frame(*self.frame)
            self.assertFalse(update.call_args.kwargs["formal_enabled"])
            v.show_training_frame(12,self.log,0)
            update.assert_called_once()
        v.training_text.configure.assert_called_with(text=WAITING)
        self.assertIsNone(v.training_timer)
        self.assertFalse(self.log.exists())

    def test_identity_refresh_keeps_original_expiry(self):
        v=self.v
        v.review_input=(SimpleNamespace(frame_id="f"),SimpleNamespace(hand_id="h"),12,(831,1475))
        v.g54_input=("f","hash",12,self.log,"test")
        v.training_frame=self.frame
        v.desktop=True
        v.archive=v.recording=v.expiry_timer=None
        v.active=0
        v.identities, v.write, v.show_training_frame = Mock(), Mock(), Mock()
        v.g54_recommendation=Mock(return_value=("status","evidence"))
        with patch.object(panel,"panel_payload",return_value={"status":{}}):
            v.refresh_identity()
        v.g54.reset_profiles.assert_called_once()
        v.training_text.configure.assert_called_with(text=WAITING)
        v.show_training_frame.assert_called_with(*self.frame)
        v.header.configure.assert_not_called()
