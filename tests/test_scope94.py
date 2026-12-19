"""Connected holdout groups and single-game opponent response evidence."""
from unittest import TestCase
import json

from poker_ai_pro.history.calibration77 import prepare
from poker_ai_pro.offline_review.profile77 import _layer
from tests.test_profiles77 import event, query, sample


class Scope94(TestCase):
    def test_connected_holdout_includes_session_and_both_archive_edges(self):
        for common in (dict(source_sha256="one"), dict(source_archive_sha256="archive"),
                       dict(source_label="clip_20261130_120045")):
            rows = [dict(r, **common) if r["player_id"]==1 else r for r in sample()]
            with self.subTest(common=common):
                group, personal, audit = query(rows)
                self.assertGreater(group[0], 0)
                self.assertEqual(personal[0], 0)
                self.assertEqual(audit["personal_reason"], "source_overlap")
                self.assertEqual(audit["personal_validation"]["excluded_training_hands"], 8)
                self.assertIn("同源", _layer(audit, "personal"))
        # A linkage through a distinct price stratum still joins two archives.
        rows = sample() + [event(80, 7, size=">pot",source_sha256="3",source_archive_sha256="bridge"),
                           event(81, 8, size=">pot",source_sha256="4",source_archive_sha256="bridge")]
        self.assertEqual(query(rows)[2]["personal_reason"], "source_overlap")

    def test_independent_training_and_peer_holdout(self):
        _, p, audit = query(sample())
        self.assertGreater(p[0], 0)
        validation = audit["personal_validation"]
        self.assertEqual(validation["split"], "earlier_disjoint_sources")
        self.assertEqual((validation["training_hands"], validation["holdout_hands"]), (8, 4))
        self.assertEqual((validation["training_sources"], validation["holdout_sources"]), (1, 1))
        self.assertLess(validation["personal_brier"], validation["peer_brier"])
        peers = [dict(r, source_sha256="4") if r["player_id"]!=1 else r for r in sample()]
        self.assertEqual(query(peers)[2]["personal_validation"]["peer_hands"], 0)
        bad = sample()
        for row in bad[-4:]:
            row["action"] = "call"
        self.assertEqual(query(bad)[2]["personal_reason"], "no_holdout_gain")

    def test_game_and_observed_only_scope(self):
        game = (3, 6, "standard")
        clean = [dict(r, game=game) for r in sample()]
        mixed = clean + [dict(r, hand_id=r["hand_id"]+100, game=(3, 6, "classic_squid"))
                         for r in sample()] + [event(99), event(101, game=(2,4,"standard"))]
        self.assertEqual(query(mixed)[0][0], 0)
        g, p, q = query(prepare(mixed, "flop", game=game))
        self.assertEqual((g, p), query(clean)[:2])
        self.assertEqual(q["scope_game_excluded"], 38)
        self.assertEqual(q["scope_game"], "3/6 standard")
        self.assertEqual(q["response_basis"], "observed_actions_only")
        self.assertIsNone(q["bluff_rate"])
        json.dumps(q, allow_nan=False)
        for attrs in (dict(source_sha256=""), dict(inferred94=True), dict(provenance="inferred")):
            self.assertEqual(query([dict(r, **attrs) for r in clean])[0][0], 0)

    def test_explicit_game_rejects_unknown_even_without_any_tagged_event(self):
        rows = sample()
        g, p, audit = query(prepare(rows, "flop", game=(3, 6, "standard")))
        self.assertEqual((g[0], p[0]), (0., 0.))
        self.assertEqual(audit["scope_game_excluded"], len(rows))
        self.assertGreater(query(prepare(rows, "flop"))[1][0], 0.)

    def test_other_price_same_hand_and_known_roster_excluded_from_peers(self):
        original = sample()
        tagged = [dict(r, participants94=(1,2,3)) if r["hand_id"]==0 else r for r in original]
        rows = tagged + [event(1, 1, seq=4, size=">pot"), event(2, 1, seq=4, street="turn")]
        _, _, q = query(rows)
        self.assertEqual(q["group_hands"], 21)
        self.assertEqual(q["excluded_shared_events"], 3)
        self.assertEqual(q["personal_hands"], 12)
        self.assertEqual(query(rows), query(prepare(rows, "flop")))

    def test_bad_depth_cannot_trigger_exact_match(self):
        _, _, q = query([dict(r, depth="invalid") for r in sample()], depth="invalid")
        self.assertEqual(q["chosen_group"], "same_position")
        self.assertEqual(q["group_unknown_depth"], 24)
        self.assertEqual(q["chosen_personal"], "same_position")
