"""A policy switch at the reserve checkpoint is separate from final confidence."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.offline_review.training_capture import display
from poker_ai_pro.offline_review.unified69 import estimate
from tests.test_confidence76 import game


def sample(previous="RAISE", final="ALL_IN"):
    displayed = "CHECK" if previous=="CHECK_FREE" else previous
    q = game(.2, other=displayed, last=final, overlap=False)
    q["samples"] = 2400
    base, pairing = q["baseline"], q["paired71"]
    base["sampling_risk"]["samples"] = 2400
    risk = dict(checkpoint=1200,endpoint=2400,triggered=True,reason="high_exposure",
                level="B",overlap=True,policy=[previous,6],neutral=[final,597])
    report = dict(samples=2400,closest=None,risk100=risk,
                  trace=[dict(samples=1200,next_samples=2400),dict(samples=2400,next_samples=None)])
    base["sampling"] = dict(adaptive97=deepcopy(report))
    pairing.update(samples=2400,adaptive97=report,plans=deepcopy(base["actions"]))
    if previous=="CHECK_FREE":
        pairing["plans"].append(["CHECK_FREE",6])
    return q


class ReserveWarning(TestCase):
    def test_change_survives_final_separation_without_relabeling(self):
        q = sample()
        original = deepcopy(q)
        old = deepcopy(q)
        old["paired71"].pop("adaptive97")
        expected = estimate(old,display)
        with patch("poker_ai_pro.solve73.solve",side_effect=AssertionError("No new solve")):
            actual = estimate(q,display)
        message = "稳健首选已改变 · 追加前（1200 次）加到 6 → 追加后（2400 次）全下到 597"
        self.assertEqual(actual["confidence"]["label"],"较稳定")
        self.assertEqual(actual["text"],expected["text"]+"\n"+message)
        self.assertEqual(dict(actual,text=expected["text"]),expected)
        self.assertEqual(q,original)

    def test_size_change_and_free_check_are_public_actions(self):
        moved = estimate(sample(final="RAISE"),display)
        self.assertIn("加到 6 → 追加后（2400 次）加到 597",moved["text"])
        checked = estimate(sample(previous="CHECK_FREE"),display)
        self.assertIn("追加前（1200 次）过牌 →",checked["text"])
        self.assertNotIn("CHECK_FREE",checked["text"])
        same = sample(previous="CHECK_FREE")
        same["baseline"]["actions"][2] = ["CHECK",6]
        same["actions"][2].update(action="CHECK",target=6)
        self.assertNotIn("稳健首选已改变",estimate(same,display)["text"])

    def test_incomplete_or_conflicting_evidence_does_not_claim_a_change(self):
        for edit in (dict(triggered=False),dict(policy=None),dict(policy=["RAISE",7]),
                     dict(endpoint=2200),dict(level="C"),dict(checkpoint=800),
                     dict(policy=["ALL_IN",597]),dict(policy=["CHECK_FREE",6])):
            with self.subTest(edit=edit):
                q = sample()
                for audit in (q["paired71"],q["baseline"]["sampling"]):
                    audit["adaptive97"]["risk100"].update(edit)
                self.assertNotIn("稳健首选已改变",estimate(q,display)["text"])
        q = sample()
        q["paired71"]["adaptive97"]["risk100"]["checkpoint"] = 600
        self.assertNotIn("稳健首选已改变",estimate(q,display)["text"])
        q = sample()
        del q["baseline"]["sampling"]
        self.assertNotIn("稳健首选已改变",estimate(q,display)["text"])
