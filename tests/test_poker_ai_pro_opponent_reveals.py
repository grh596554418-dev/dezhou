import unittest

from poker_ai_pro.history.action_profiles import cards, opponent_reveals


class OpponentRevealTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(ordinal=1, seat=1, player_id=2, observed_name="Opponent",
                        canonical_name="Opponent", hole_cards_raw=None)
        self.board = ("2s", "3h", "4d")

    def events(self, raw=None, settlement=None, reviewed=(), hero=1):
        return list(opponent_reveals(self.row, raw or {}, settlement or {}, self.board, reviewed, hero))

    def test_requires_visible_legacy_cards_or_explicit_review(self):
        role = {"hand_players": [{"sample_role": "showdown", "hole_cards": None}]}
        self.assertEqual(self.events(role), [])
        role["hand_players"][0]["hole_cards"] = self.row["hole_cards_raw"] = "10h,Ad"
        self.assertEqual(self.events(role)[0]["cards"], ["Ad", "Th"])
        self.assertIsNone(cards("10h,Th", (2,)))
        self.assertEqual(self.events(settlement={"showdown": False, "cards": {"1": ["As", "Kh"]}}), [])

    def test_preserves_unknown_voluntary_reveal_and_excludes_hero(self):
        reviewed = [dict(kind="voluntary", cards=None, evidence="one face and one back",
                         frames_json="[17,18]")]
        event, = self.events({"hand": "replay-id"}, reviewed=reviewed)
        self.assertEqual((event["kind"], event["cards"], event["frames"]), ("voluntary", None, [17, 18]))
        self.assertEqual(self.events(reviewed=reviewed, hero=2), [])
        self.assertEqual(self.events({"hand": {"hero_name": "Opponent"}}, reviewed=reviewed), [])
