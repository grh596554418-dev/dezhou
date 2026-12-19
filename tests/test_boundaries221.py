"""Check request reuse across independently captured frames and actual decision changes."""
from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from tests import test_heads_up217 as flop, test_profile_names216 as profiles, test_unified69 as exact
from tests.test_advice184 import model


class Boundaries221(TestCase):
    def prepare(self, cls):
        case = cls()
        self.addCleanup(case.doCleanups)
        case.setUp()
        return case

    def controller(self, engine):
        advice = TrainingAdvice(clock=lambda: 0, evaluate_tree=engine)
        self.addCleanup(advice.close)
        return advice

    def test_hundred_frames_then_larger_bet(self):
        hand = self.prepare(flop.HeadsUp217)
        solver = Mock(side_effect=lambda *a, **kw: model())
        advice = self.controller(solver)
        evaluate = hand.engine.evaluate

        def frame(state, **kw):
            kw["frame"] = hand.f.index
            if amount != 40:
                bets = (0,) * 7 + (amount, 0)
                state = replace(state, pot=42+amount, contributions=bets,
                                stacks=state.stacks[:7]+(991-amount, state.stacks[8]))
                kw["tracker"].balanced["flop"] = (bets, ())
                kw["route"][-1] = replace(kw["route"][-1], amount=amount)
                kw["observation"].fields.update({"pot.total": Field(state.pot, 1),
                                                 "seat.8.bet": Field(amount, 1)})
            return evaluate(state, **kw)

        with patch.object(hand.engine, "evaluate", frame):
            amount = 40
            frames = set()
            for i in range(100):
                row = hand.decide(None if i%2 else 700+i, missing=bool(i%2))
                if i % 3:
                    row["legal_actions"] = [dict(reversed(list(action.items()))) for action in row["legal_actions"]]
                frames.add(row["input_snapshot"]["replay"]["frame"])
                advice.update(row)
                if i == 0:
                    job = advice.job
                    job.result(timeout=5)
                else:
                    self.assertIs(advice.job, job)
                    self.assertEqual(advice.decision["status"], "ready")
            self.assertEqual(len(frames), 100)
            self.assertEqual(solver.call_count, 1)
            self.assertEqual(advice.jobs221.snapshot()["counts"],
                             dict(started=1, reused=99, cancelled=0, completed=1, adopted=1, expired=0))
            amount = 60
            changed = hand.decide()
            self.assertFalse(advice.compatible221(changed))
            advice.update(changed)
            self.assertIsNot(advice.job, job)
            advice.job.result(timeout=5)
            advice.update(changed)
            self.assertEqual(advice.rendered[1]["panel_route"][-1]["amount"], 60)
            self.assertEqual(solver.call_count, 2)

    def test_delayed_old_profile_cannot_publish(self):
        case = self.prepare(profiles.Profiles216)
        entered, release = Event(), Event()
        seen = []

        def slow(row, **kw):
            player = row["input_snapshot"]["replay"]["reviewed_player_ids"]["8"]
            seen.append(player)
            if player == 8:
                entered.set()
                release.wait(10)
            return dict(model(), history_fallback=str(player))

        advice = self.controller(slow)
        try:
            advice.update(case.result())
            old = advice.job
            self.assertTrue(entered.wait(5))
            alias = case.result(name="manual")
            self.assertTrue(advice.compatible221(alias))
            advice.update(alias)
            self.assertIs(advice.job, old)
            fresh = case.result(19)
            self.assertFalse(advice.compatible221(fresh))
            advice.update(fresh)
            self.assertIsNot(old, advice.job)
            self.assertFalse(advice.decision["actions"])
            self.assertIsNone(advice.rendered)
        finally:
            release.set()
        with self.assertRaises(CancelledError):
            old.result(timeout=5)
        advice.job.result(timeout=5)
        advice.update(fresh)
        self.assertEqual(seen, [8, 19])
        self.assertEqual(advice.rendered[0]["history_fallback"], "19")
        self.assertEqual(advice.rendered[1]["reviewed_player_ids"], {"8": 19})
        self.assertEqual(advice.jobs221.snapshot()["counts"]["started"], 2)

    def test_exact_rechecked_on_legality_loss_and_return(self):
        solver = Mock(return_value=model())
        advice = self.controller(solver)
        legal = exact.test_case()
        advice.update(legal, formal_enabled=True)
        self.assertEqual(advice.decision["source"], "formal")
        solver.assert_not_called()
        rejected = exact.test_case()
        rejected["legal_actions"][0]["legality_status"] = "UNKNOWN"
        self.assertFalse(advice.compatible221(rejected, formal_enabled=True))
        advice.update(rejected, formal_enabled=True)
        self.assertNotEqual(advice.decision["source"], "formal")
        self.assertFalse(advice.decision["actions"])
        self.assertIsNone(advice.job)
        solver.assert_not_called()
        advice.update(legal, formal_enabled=True)
        self.assertEqual(advice.decision["source"], "formal")
        self.assertEqual(advice.decision["actions"], [dict(action="CALL", target=30)])
        solver.assert_not_called()

    def test_fallback_only_on_verified_menu(self):
        entered, release = Event(), Event()

        def fallback(*args, **kw):
            entered.set()
            release.wait(10)
            return model()

        solver = Mock(side_effect=fallback)
        advice = self.controller(solver)
        allowed = exact.test_case()
        allowed["legal_actions"].append(dict(action_type="FOLD", min_amount=0, max_amount=0,
                                             target_amount=0, step=1, legality_status="VERIFIED"))
        try:
            advice.update(allowed, formal_enabled=False)
            self.assertTrue(entered.wait(5))
            self.assertTrue(advice.pending)
            self.assertNotEqual(advice.decision["source"], "formal")
            self.assertFalse(advice.decision["actions"])
        finally:
            release.set()
        advice.job.result(timeout=5)
        advice.update(allowed, formal_enabled=False)
        self.assertEqual(advice.decision["source"], "estimate")
        self.assertEqual([a["action"] for a in advice.decision["actions"]], ["FOLD"])
        advice.update(allowed, formal_enabled=True)
        solver.assert_called_once()
        self.assertEqual(advice.decision["source"], "formal")
        self.assertEqual(advice.decision["actions"], [dict(action="CALL", target=30)])
