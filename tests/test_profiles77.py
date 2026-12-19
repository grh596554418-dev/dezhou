from unittest import TestCase

from poker_ai_pro.history import calibration77, postmix67, raise_responses
from poker_ai_pro.history.response_models import GAME, HELD_OUT_SOURCES


def event(hand, player=2, action="call", **fields):
    row = dict(hand_id=hand, seq=3, position="BB", player_id=player,
               street="flop", action=action, active=3, prior_call=False,
               raise_number="first", size="<=pot", depth="<=100bb",
               as_of_julian=hand+1, source_sha256=str(hand//8))
    return dict(row, **fields)


def query(rows, **fields):
    context = dict(street="flop", kind="first", active=3, position="BB",
                   prior=False, size="<=pot", depth="<=100bb", player=1)
    return calibration77.mixes(rows, **dict(context, **fields))


def sample():
    return ([event(i, 2+i%2) for i in range(24)]
            + [event(i, 1, "fold") for i in range(24, 36)])


class Profiles(TestCase):
    def test_independent_hands_not_record_volume(self):
        repeated = [event(i//4, 2+i%4, seq=3+i%4) for i in range(44)]
        self.assertEqual(query(repeated)[0][0], 0.)
        rows = [event(0, 2+i, "fold", seq=3+i) for i in range(6)] + [event(i) for i in range(1, 12)]
        group, _, audit = query(rows + rows)
        self.assertEqual(audit["group"]["opportunities"], 17)
        self.assertEqual(audit["group_hands"], 12)
        self.assertAlmostEqual(group[1]/group[0], 1/12)
        self.assertAlmostEqual(group[2]/group[0], 11/12)
        # Both copies of a conflicting decision are discarded.
        self.assertFalse(query(rows + [event(1, action="raise")])[0][0])

    def test_no_cross_street_price_game_format_or_hidden_source(self):
        for change in (dict(street="turn"), dict(size=">pot"), dict(kind="reraise"), dict(active=2)):
            self.assertEqual(query(sample(), **change)[0][0], 0.)
        for change in (dict(player_id=None), dict(source_archive_sha256=next(iter(HELD_OUT_SOURCES))),
                       dict(source_label="video_20261204_1849")):
            self.assertFalse(query([dict(r, **change) for r in sample()])[0][0])
        for identity in (None, "1", True, -1):
            _, p, audit = query(sample(), player=identity)
            self.assertEqual(p[0], 0.)
            self.assertEqual(audit["personal_reason"], "identity_unconfirmed")

    def test_specificity_unknown_depth_and_single_source_shrinkage(self):
        rows = sample()[:24]
        exact = query(rows)[0][0]
        general = query(rows, active=5)[0][0]
        single = query([dict(r, source_sha256="only") for r in rows])[0][0]
        unknown, _, audit = query([dict(r, depth=None) for r in rows])
        self.assertEqual(audit["chosen_group"], "same_position")
        self.assertEqual(audit["group_unknown_depth"], 24)
        self.assertTrue(0 < general < unknown[0] < exact < .25)
        self.assertLess(single, exact)
        self.assertEqual(query(rows, depth=None)[2]["chosen_group"], "same_position")
        self.assertIsNone(audit["bluff_rate"])

    def test_personal_improves_heldout_and_cannot_reappear_as_group(self):
        rows = sample() + [event(i, 4, "raise", seq=4) for i in range(24, 36)]
        for street in ("preflop", "flop", "turn", "river"):
            g, p, audit = query([dict(r, street=street) for r in rows], street=street)
            self.assertEqual((audit["group_hands"], audit["personal_hands"]), (24, 12))
            self.assertEqual(audit["excluded_shared_events"], 12)
            self.assertEqual((g[2], p[1]), (g[0], p[0]))
            self.assertTrue(0 < p[0] < .25)
            validation = audit["personal_validation"]
            self.assertEqual(validation["holdout_hands"], 4)
            self.assertLess(validation["personal_brier"], validation["peer_brier"])
            prior = (.1, .2, .7)
            result = raise_responses.shrunk_response(raise_responses.shrunk_response(prior, g), p)
            self.assertAlmostEqual(sum(result), 1.)
            self.assertAlmostEqual(result[2], prior[2]*audit["prior_weight"])
            self.assertAlmostEqual(result[0], prior[0]*audit["prior_weight"] + p[0])
            self.assertEqual(g[3], 0.)

    def test_failed_or_unordered_holdout_keeps_peers_clean(self):
        rows = sample()
        for row in rows[-4:]:
            row["action"] = "call"
        g, p, audit = query(rows)
        self.assertEqual(audit["personal_reason"], "no_holdout_gain")
        self.assertEqual(p[0], 0.)
        self.assertEqual(g[1], 0.)
        self.assertEqual(audit["group_hands"], 24)
        self.assertEqual(query(rows[:-1])[2]["personal_reason"], "insufficient_hands")
        rows[-1].pop("as_of_julian")
        self.assertEqual(query(rows)[2]["personal_reason"], "time_unknown")
        self.assertEqual(query([dict(r, as_of_julian=7) for r in rows])[2]["personal_reason"],
                         "insufficient_prefix")

    def test_legacy_switch(self):
        old = postmix67.mixes(sample(), street="flop", kind="first", active=3, position="BB",
                              prior=False, size="<=pot", depth="<=100bb", player=1)
        self.assertEqual(old[0][0], .25)
        self.assertEqual(old[1][0], .25)
        self.assertLess(query(sample())[1][0], old[1][0])

    def test_preflop_scan_excludes_hero_by_id(self):
        from tests.test_postscan67 import Postscan67
        case = Postscan67()
        case.setUp()
        self.addCleanup(case.doCleanups)
        db = case.db
        db.execute("DELETE FROM events WHERE seq>=4")
        for seq, actor, kind, amount in ((4, 2, "raise", 18), (5, 3, "call", 12), (6, 1, "call", 12)):
            db.execute("INSERT INTO events VALUES(1,?,?,'preflop',?,?,?,?,'{}','imported')",
                       (seq, actor, kind, amount, str(amount), "raise_to" if kind == "raise" else "incremental"))
        args = None, GAME, "2026-01-02", ""
        legacy = list(raise_responses.scan(*args, connection=db))
        current = list(raise_responses.scan(*args, connection=db, exclude_hero=True))
        self.assertEqual([x["position"] for x in legacy], ["BB", "BTN"])
        self.assertEqual([x["position"] for x in current], ["BB"])
