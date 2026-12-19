import json
import sqlite3
import unittest

from poker_ai_pro.history.replay_import import _duplicate


class SheetReplay160(unittest.TestCase):
    def setUp(self):
        self.source, self.target = [sqlite3.connect(":memory:") for _ in range(2)]
        for db in (self.source, self.target):
            self.addCleanup(db.close)
            db.row_factory = sqlite3.Row
            db.executescript("""
                CREATE TABLE sources(id,locator,sha256,platform);
                CREATE TABLE roster(hand_id,seat,observed_name);
                CREATE TABLE hands(id,source_id,sb,bb,mode,board_raw,settlement_json,
                                   content_hash,external_key,dedup_key,raw_json);
                CREATE TABLE events(hand_id,seq,roster_ordinal,street,kind,amount);
            """)
        self.source.execute("INSERT INTO sources VALUES(1, ?, 'video','wepoker')",
                            ("sessions/20261204_184901_a7c84949/video.mp4",))
        self.source.execute("INSERT INTO roster VALUES (19,8,'A')")
        self.target.execute("INSERT INTO sources VALUES(1, ?, 'manual','wepoker')",
                            ("hands.xlsx#video_20261204_1849",))
        self.target.execute("""INSERT INTO hands VALUES
            (1142,1,3,6,'classic_squid','Ks,3s,3h,Kh',?,'old','prior',NULL,'{}')""",
            (json.dumps({"observed_net":{"A":230,"B":-105}}),))

    def matches(self, **changes):
        hand = dict(id=19, source_id=1, sb=3, bb=6, mode="classic_squid", board_raw="Ks,3s,3h,Kh",
                    content_hash="new", dedup_key=None, raw_json="{}", external_key="replay",
                    settlement_json=json.dumps({"net":230, "winner":8, "refund":171}))
        return _duplicate(self.source, self.target, dict(hand, **changes), "video")

    def test_matching_session_and_result(self):
        self.assertTrue(self.matches())
        for change in (dict(sb=2), dict(bb=4), dict(mode="standard"), dict(board_raw="Ks,3s,3h"),
                       dict(settlement_json=json.dumps({"winner":8, "net":231}))):
            self.assertFalse(self.matches(**change))
        self.source.execute("UPDATE roster SET observed_name='AA'")
        self.assertFalse(self.matches())

    def test_different_session_or_short_board(self):
        self.target.execute("UPDATE sources SET locator='hands.xlsx#video_20261204_1850'")
        self.assertFalse(self.matches())
        self.target.execute("UPDATE sources SET locator='hands.xlsx#video_20261204_1849'")
        for board in ("", "Ks,3s", "Ks,3s,Ks"):
            self.target.execute("UPDATE hands SET board_raw=?", (board,))
            self.assertFalse(self.matches(board_raw=board))
