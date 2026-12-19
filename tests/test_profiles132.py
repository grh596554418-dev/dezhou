import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import profiles132 as p
from poker_ai_pro.history import store
from tests.spots55 import table
from tests.test_tree77 import history_db


def rows(n=16):
    return [dict(hand=i,source=f"hidden-{i//4}",at=1000+i,street="preflop",seq=1,
                 kind="first",size="<=pot",action="fold" if i%3 else "call")
            for i in range(n)]


def database(path):
    db=history_db(table(3,"preflop"))
    dest=store.connect(path)
    try:
        db.backup(dest)
        # Three 3-chip antes plus three calls to 18 = 63, or two to 18
        # plus a folded SB's 3 = 48. Rake floors to one chip.
        dest.execute("""UPDATE hands SET settlement_json=CASE WHEN id<=12
                    THEN '{"pot":63,"payout":62}' ELSE '{"pot":48,"payout":47}' END""")
        dest.execute("UPDATE hands SET board_raw='Ah,2s,3c,4d,5s'")
        for i in range(1,29):
            seq=5
            for street in ("flop","turn","river"):
                for seat in ((2,3,1) if i<=12 else (3,1)):
                    seq+=1
                    dest.execute("""INSERT INTO events VALUES(?,?,?,?,'check',0,'0','incremental','{}','imported')""",
                                 (i,seq,seat,street))
        dest.commit()
    finally:
        dest.close()
        db.close()


class Profiles132(TestCase):
    def test_read_only_and_private(self):
        with TemporaryDirectory() as tmp:
            db=Path(tmp)/"test.sqlite"
            database(db)
            before=db.read_bytes()
            q=p.pool(db,cutoff="2025-12-25T00:00:00Z")
            self.assertEqual(q["summary"]["usable_hands"],24)
            self.assertEqual(q["summary"]["opportunities"],24)
            self.assertEqual(q["summary"]["database_hands"],28)
            self.assertEqual(q["status"],"shrunk")
            for private in ("Zoom11","test.sqlite","target","personal_train","player_id","hand_id"):
                self.assertNotIn(private,json.dumps(q))
            for extra in (dict(bb=4),dict(squid=True)):
                self.assertEqual(p.pool(db,**extra)["status"],"insufficient")
            self.assertEqual(p.pool(db,cutoff="2025-12-01T00:00:00Z")["summary"]["usable_hands"],0)
            self.assertEqual(db.read_bytes(),before)

    def test_missing_or_invalid_settlement_and_reserved_source(self):
        with TemporaryDirectory() as tmp:
            db=Path(tmp)/"test.sqlite"
            database(db)
            writable=store.connect(db)
            writable.execute("UPDATE hands SET settlement_json=NULL WHERE id<=12")
            writable.execute("""UPDATE hands SET settlement_json='{"pot":48,"payout":1}' WHERE id=13""")
            writable.commit()
            writable.close()
            q=p.pool(db)
            self.assertEqual(q["summary"]["prescreen_hands"],27)  # one reserved source
            self.assertEqual(q["summary"]["usable_hands"],14)

    def test_shrinkage_and_hand_caps(self):
        data=rows()
        first=p.fit(data)
        twice=p.fit(data+data)
        self.assertEqual(first["all"]["probabilities"],twice["all"]["probabilities"])
        self.assertEqual(first["all"]["weight"],16/40)
        self.assertAlmostEqual(first["all"]["probabilities"][0],(10+24*.55)/40)
        self.assertFalse(p.fit(rows(3)))
        self.assertFalse(p.fit([dict(x,source="one") for x in data]))
        self.assertEqual(p.predict({},data[0]),("prior",list(p.PRIOR)))

    def test_frozen_nontransferable_and_no_database(self):
        with patch.object(p,"_snapshot",return_value=(rows(),{})):
            q=p.pool(Path("unused"))
        self.assertEqual(p.checked(q,False,6),q["model"])
        with self.assertRaises(ValueError):
            p.checked(q,True,6)
        q["model"]["all"]["probabilities"][0]=0.
        with self.assertRaises(ValueError):
            p.checked(q,False,6)
        self.assertEqual(p.pool(None)["status"],"not_provided")
