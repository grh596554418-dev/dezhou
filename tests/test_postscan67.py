"""No player history or live process required."""
import json
import sqlite3
from unittest import TestCase

from poker_ai_pro.history import postscan67,store
from poker_ai_pro.history.response_models import GAME,HELD_OUT_SOURCES


class Postscan67(TestCase):
    def setUp(self):
        db=self.db=sqlite3.connect(':memory:')
        db.row_factory=sqlite3.Row
        self.addCleanup(db.close)
        store.migrate(db)
        db.execute("INSERT INTO sources VALUES(1,'file','source','test','wepoker','2026-01-01')")
        db.execute("""INSERT INTO hands(id,source_id,external_key,content_hash,legacy_source,sb,bb,mode,raw_json,review_status,board_raw)
            VALUES(1,1,'hand','digest','synthetic',3,6,'classic_squid',?,'verified','As,3c,4c,Js,7s')""",
            (json.dumps({'ended_utc':'2026-01-01T00:00:00Z'}),))
        for i,(name,pos) in enumerate((('Zoom11','BTN'),('player2','SB'),('player3','BB')),1):
            pid=store.ensure_player(db,'wepoker',name)
            db.execute('INSERT INTO roster(hand_id,ordinal,observed_name,player_id,position,dealt) VALUES(1,?,?,?,?,1)',
                       (i,name,pid,pos))
        seq=0
        for street,line in (
            ('preflop',[(2,'blind',3),(3,'blind',6),(1,'call',6),(2,'call',3),(3,'check',0)]),
            ('flop',[(2,'check',0),(3,'bet',18),(1,'call',18),(2,'raise',48),(3,'call',30),(1,'call',30)]),
            ('turn',[(2,'bet',90),(3,'fold',0),(1,'call',90)]),
            ('river',[(2,'check',0),(1,'bet',210),(2,'fold',0)])):
            for actor,kind,value in line:
                seq+=1
                db.execute("INSERT INTO events VALUES(1,?,?,?,?,?,?,?,'{}','imported')",
                    (seq,actor,street,kind,value,str(value),'raise_to' if kind=='raise' else 'incremental'))

    def rows(self,source='',cutoff='2026-01-02'):
        return list(postscan67.scan(None,GAME,cutoff,source,connection=self.db))

    def test_street_order_and_price(self):
        self.db.execute('PRAGMA query_only=ON')
        a,b,c,d=self.rows()
        self.assertEqual((a['street'],a['action'],a['position'],a['prior_call'],a['pot_before'],a['size']),
                         ('flop','raise','SB',True,27,'<=pot'))
        self.assertEqual((b['raise_number'],b['faced'],b['increase'],b['pot_before'],b['prior_call']),
                         ('reraise',30,30,63,False))
        self.assertEqual((c['street'],c['active'],c['pot_before']),('turn',3,171))
        self.assertEqual((d['street'],d['active'],d['pot_before']),('river',2,351))
        self.assertNotIn(store.exact_player(self.db,'wepoker','Zoom11'),[r['player_id'] for r in (a,b,c,d)])

    def test_source_time_game(self):
        self.assertEqual(self.rows(source='source'),[])
        self.assertEqual(self.rows(cutoff='2026-01-01T00:00:00Z'),[])
        self.assertEqual(list(postscan67.scan(None,(2,4,'standard'),'2026-01-02','',connection=self.db)),[])
        self.db.execute("UPDATE sources SET sha256=?",(next(iter(HELD_OUT_SOURCES)),))
        self.assertEqual(self.rows(),[])

    def test_reject_bad_prefix(self):
        for change in ("kind='allin'","amount=29","roster_ordinal=1","provenance='unknown'","amount_semantics=NULL"):
            self.db.execute('SAVEPOINT bad')
            self.db.execute('UPDATE events SET '+change+' WHERE seq=10')
            self.assertEqual(self.rows(),[],change)
            self.db.execute('ROLLBACK TO bad')
            self.db.execute('RELEASE bad')
        self.db.execute('DELETE FROM events WHERE seq=11')
        self.assertEqual(self.rows(),[])

    def test_later_failure_does_not_rewrite_completed_street(self):
        initial=self.rows()
        self.db.execute("UPDATE events SET kind='allin' WHERE seq=14")
        self.assertEqual(self.rows(),initial[:2])
