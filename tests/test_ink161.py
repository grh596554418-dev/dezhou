"""No text recognition or live capture for nameplate continuity."""
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from poker_ai_pro import h5_names, replay_cues
from poker_ai_pro.calibration import H5_831
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review.identities import avatar_match


def sample(label, geometry="compact", intensity=232):
    frame = np.full((984, 556, 3), 42, np.uint8)
    x, y, _, _ = h5_names.name_rect(2, geometry)
    cv2.putText(frame, label, (x+29, y+16), cv2.FONT_HERSHEY_SIMPLEX, .45,
                (intensity,)*3, 1, cv2.LINE_AA)
    return frame


class Ink161(TestCase):
    def test_texture_and_contrast(self):
        for geometry in ("full", "compact"):
            def ink(text, level=232):
                return replay_cues.nickname_signature(sample(text, geometry, level), geometry, 2)
            a = ink("Alice")
            self.assertEqual(len(bytes.fromhex(a)), 120)
            self.assertIs(avatar_match(a, ink("Alice", 173)), True)
            self.assertIsNot(avatar_match(a, ink("M79RX")), True)
            self.assertIsNone(ink(""))
            self.assertIsNone(ink("Alice", 70))

    def test_only_desktop_h5_even_after_ocr_is_locked(self):
        reader = replay_cues.ReplayVision(H5_831, None, None, None,
                                          read_table_id=False, nickname_ocr=True)
        reader.nickname_seats.clear()
        fields = {"layout.table_variant": Field("compact", 1)}
        fields.update({f"seat.{i}.occupied": Field(True, 1) for i in range(1, 10)})
        fields.update({f"board.{i}": Field(False, 1) for i in range(1, 6)})
        base = Observation("f", "desktop", 1, "h5", fields)
        frame = sample("Alice")
        def view():
            obs = reader._read_frame(frame, None, (831, 1475), "f", "desktop", 1)
            return {k: v for k, v in obs.fields.items() if k.endswith(".nickname_signature")}
        with (patch.object(replay_cues.LegacyVision, "_read_frame", return_value=base),
              patch.object(h5_names, "ocr_names", side_effect=AssertionError)):
            data = view()
            self.assertEqual(list(data), ["seat.2.nickname_signature"])
            self.assertGreaterEqual(data["seat.2.nickname_signature"].confidence, .78)
            self.assertNotIn("seat.2.nickname_signature", base.fields)
            reader.read_table_id = True
            self.assertFalse(view())
            reader.read_table_id = False
            reader.nickname_ocr = False
            self.assertFalse(view())
            reader.nickname_ocr = True
            fields["seat.2.occupied"] = Field(False, 1)
            self.assertFalse(view())

    def test_only_identity_check_receives_ink_even_when_frozen(self):
        from unittest.mock import MagicMock, Mock
        from tests import test_panel84
        from poker_ai_pro.offline_review import panel

        key = "seat.2.nickname_signature"
        for frozen in (False, True):
            fixture = test_panel84.Panel84()
            fixture.setUp()
            self.addCleanup(fixture.doCleanups)
            p = fixture.v
            fixture.frame()
            del p.update_identities
            p.identities.room_changed = False
            p.identities.changed_seats = set()
            p.identities.rescan_seats = set()
            p.audit141 = MagicMock(directory146=None)
            p.freeze_stale92 = Mock(return_value=frozen)
            obs = p.vision.read.return_value
            obs.fields[key] = Field("ab"*120, .9)
            obs.fields["identity.table_id"] = Field("123456", .9)
            self.assertTrue(p.advance(), getattr(p, "last_notice", ""))
            self.assertIn(key, obs.fields)
            if frozen:
                p.identities.update.assert_not_called()
            else:
                self.assertIn(key, p.identities.update.call_args.args[0].fields)
                self.assertNotIn(key, p.tracker.apply.call_args.args[0].fields)
            self.assertNotIn(key, panel.panel_payload.call_args.args[0].fields)
            self.assertNotIn(key, p.audit141.submit.call_args.args[2].fields)
