"""Synthetic approval boundary. No raw history or real player names required."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.history import approved66, store
from poker_ai_pro.history.raise_responses import scan
from poker_ai_pro.history.response_models import GAME, training_allowed


class Approval66(TestCase):
    def setUp(self):
        db = self.db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        store.migrate(db)
        db.execute("INSERT INTO sources VALUES(1,'file','source','test','wepoker','2026-01-01')")
        db.execute("""INSERT INTO hands(id,source_id,external_key,content_hash,legacy_source,sb,bb,mode,raw_json,review_status)
                       VALUES(1,1,'test','hash','video_20261204_1849',3,6,'classic_squid',?,'verified')""",
                   (json.dumps({'ended_utc':'2026-01-01T00:00:00Z'}),))
        for i in (1,2,3):
            db.execute("INSERT INTO roster(hand_id,ordinal,observed_name) VALUES(1,?,?)",(i,str(i)))
        for i,(actor,kind,value) in enumerate(((2,'blind',3),(3,'blind',6),(1,'raise',24),
                                               (2,'fold',None),(3,'call',18)),1):
            db.execute("""INSERT INTO events VALUES(1,?,?,'preflop',?,NULL,?,NULL,'{}','imported')""",
                       (i,actor,kind,value))
        h = db.execute("SELECT h.*,s.sha256 FROM profile_hands h JOIN sources s ON s.id=h.source_id").fetchone()
        self.key = approved66.fingerprint(h,db.execute('SELECT * FROM roster'),db.execute('SELECT * FROM events'))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'approved.json'
        raw = json.dumps([self.key]).encode()
        self.path.write_bytes(raw)
        context = patch.multiple(approved66,ASSET=self.path,EXPECTED=sha256(raw).hexdigest())
        context.start()
        self.addCleanup(context.stop)
        self.ledger = [dict(e,amount=int(e['raw_amount']) if e['raw_amount'] else None,
                            amount_semantics='raise_to' if e['kind']=='raise' else 'incremental')
                       for e in db.execute('SELECT * FROM events ORDER BY seq')]
        def project(hand,roster,events):
            return [dict(r,dealt=1,position=pos) for r,pos in zip(roster,('BTN','SB','BB'))],self.ledger,{}
        stub = patch.dict(sys.modules,{'poker_ai_pro.history.recovery66':SimpleNamespace(recover=project)})
        stub.start()
        self.addCleanup(stub.stop)

    def rows(self,source='',cutoff='2026-01-02',**kw):
        return list(scan(None,GAME,cutoff,source,connection=self.db,**kw))

    def test_only_reviewed_inputs_are_projected(self):
        self.db.execute('PRAGMA query_only=ON')
        self.assertEqual(self.rows(recover_legacy=False),[])
        audit={}
        rows=self.rows(audit=audit)
        self.assertEqual([x['action'] for x in rows],['fold','call'])
        self.assertEqual({x['recovery66'] for x in rows},{self.key})
        self.assertEqual(audit['flow']['recovered_legacy_hands'],1)
        self.assertFalse(any(training_allowed(x) for x in rows))
        self.assertFalse(self.rows(source='source'))
        self.assertFalse(self.rows(cutoff='2026-01-01'))
        self.assertEqual(self.db.execute('SELECT count(dealt) FROM roster').fetchone()[0],0)

    def test_source_roster_event_and_manifest_changes(self):
        for sql in ("UPDATE events SET raw_amount='99'", "UPDATE roster SET observed_name='x'",
                    "UPDATE sources SET sha256='other'", "UPDATE hands SET content_hash='z'"):
            self.db.execute('SAVEPOINT change_input')
            self.db.execute(sql)
            self.assertFalse(self.rows())
            self.db.execute('ROLLBACK TO change_input')
            self.db.execute('RELEASE change_input')
        self.assertEqual(len(self.rows()),2)
        self.path.write_bytes(self.path.read_bytes()+b' ')
        self.assertFalse(self.rows())

    def test_projected_ledger_must_still_reconcile(self):
        self.ledger[-1]['amount']=19
        self.assertFalse(self.rows())
