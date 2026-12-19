from unittest import TestCase
from unittest.mock import Mock, patch
from poker_ai_pro.offline_review.panel import Panel


class Expiry(TestCase):
    def test_replacement_and_close(self):
        view = Panel.__new__(Panel)
        view.root = Mock()
        view.root.after.side_effect = ['old', 'current']
        view.frames = Mock()
        view.archive = view.recording = view.training_advice = view.expiry_timer = None
        view.latest = {}
        with patch('poker_ai_pro.offline_review.panel.perf_counter_ns', return_value=42):
            view.active = 1
            view.expire(1, 42)
            view.active = 2
            view.expire(2, 42)
            view.expire(1, 42)
        view.root.after_cancel.assert_called_once_with('old')
        self.assertEqual(view.expiry_timer, 'current')
        view.close()
        view.root.after_cancel.assert_called_with('current')
        self.assertIsNone(view.expiry_timer)
        view.root.destroy.assert_called_once()
