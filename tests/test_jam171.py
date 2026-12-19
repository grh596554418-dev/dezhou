"""Synthetic response forecasts must never substitute for reviewed history."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, bots113, dynamic167, jam171
from poker_ai_pro.round162 import Round
from tests.test_profiles77 import sample, query


class Jam171(TestCase):
    def test_seeded_calibration_against_independent_bot_draws(self):
        # Identical public context, independently sampled decisions from
        # every style. The simulation never receives these seeds or styles.
        for board, hand in (((), ("As","Jd")), (("Ad","5d","2s"), ("As","Jd")),
                            (("Kd","8s","3s","2c"), ("As","Js"))):
            v = SimpleNamespace(board=board, hand=hand, position="CO", bb=6, stack=420,
                minimum=None, raises=2, due=420, call=420, pot=576, seat=4, history=())
            p = jam171.bot_probability(hand,board,420,6,"CO",420,576,2,3)
            calls = sum(bots113.make_bot(style,seed=seed,holders=(),open_players=3)(v)[0]=="CALL"
                        for style in bots113.STYLES for seed in range(741710,742110))
            self.assertAlmostEqual(p, calls/4000, delta=.035)

    def test_history_gates_and_independent_hand_counts(self):
        game = (3,6,"classic_squid")
        rows = [dict(r, game=game, street="preflop", certified171=True, faced=222,
                     pot_at_call171=680, pot_before=430) for r in sample()]
        key = jam171.band(222,680,430,6,False)
        db = jam171.indexes(rows+rows, game)
        group, personal, audit = query(db[key],street="preflop")
        self.assertGreater(group[0],0)
        self.assertGreater(personal[0],0)
        self.assertEqual(audit["personal_hands"],12)
        self.assertEqual(audit["group_hands"],24)
        for changed in (dict(game=(2,4,"classic_squid")), dict(game=(3,6,"standard")),
                        dict(inferred94=True), dict(certified171=False),
                        dict(pot_at_call171=230), dict(prior_call=True)):
            mixed = rows[:11]+[dict(r,**changed) for r in rows[11:]]
            group, personal, _ = query(jam171.indexes(mixed,game)[key],street="preflop")
            self.assertEqual((group[0],personal[0]),(0,0))

    def test_bot_requires_bound_offline_snapshot_and_absent_history(self):
        replay = dict(data_class="DEMO", table_id="offline121", dynamic164=dict(detail="offline167"),
                      legal_rule_profile=dict(source="synthetic"))
        d = SimpleNamespace(desktop=False)
        self.assertTrue(jam171.synthetic(replay,d,None,None))
        for invalid in (dict(data_class="VERIFIED"),dict(table_id="live"),dict(dynamic164={}),
                        dict(reviewed_player_ids={"2":1}),dict(legal_rule_profile={})):
            self.assertFalse(jam171.synthetic(dict(replay,**invalid),d,None,None))
        self.assertFalse(jam171.synthetic(replay,None,None,None))
        self.assertFalse(jam171.synthetic(replay,d,"db",None))
        self.assertFalse(jam171.synthetic(replay,d,None,object()))
        self.assertFalse(jam171.synthetic(replay,SimpleNamespace(desktop=True),None,None))

    def test_joint_paths_exclude_already_all_in_and_free_checks(self):
        t = jam171.Summary(False,[6])
        shove = (1,"ALL_IN",100)
        t.observe([shove,(5,"CHECK",100)])
        self.assertIsNone(t.report()["any_continue"])
        t.observe([shove,(2,"FOLD",0),(3,"FOLD",0)])
        t.observe([shove,(2,"CALL",100),(3,"ALL_IN",170),(4,"CALL",170)])
        audit = t.report()
        self.assertEqual(audit,json.loads(json.dumps(audit)))
        self.assertEqual(audit["already_all_in"],[6])
        self.assertEqual(set(audit["seats"]),{"2","3"})
        self.assertEqual(audit["any_continue"],.5)
        self.assertEqual(audit["counts"],{"0":1,"2":1})

    def test_bound_model_changes_real_engine_branch(self):
        seats = {s:f"p{s}" for s in range(1,8)}
        state = Round(list(seats.values()),[],[])
        actual = base73.run
        observed = []
        def wrap(record, **opts):
            q = actual(record, **opts)
            observed.append(q["baseline"]["jam171"])
            return q
        with patch.object(base73, "run", wrap):
            dynamic167.simulate(74171,seats,state,2,engine=True,samples=24)
            with patch.object(jam171, "synthetic", return_value=False):
                old = len(observed)
                dynamic167.simulate(74171,seats,state,2,engine=True,samples=24)
        self.assertEqual(observed[0]["paths"],24)
        self.assertNotEqual(observed[0]["any_continue"], observed[old]["any_continue"])


    def test_sql_certification_and_zero_remaining_depth(self):
        from tests.test_postscan67 import Postscan67
        from poker_ai_pro.history.raise_responses import scan, bands
        from poker_ai_pro.history.response_models import GAME
        f = Postscan67()
        f.setUp()
        self.addCleanup(f.doCleanups)
        db = f.db
        db.execute("DELETE FROM events WHERE seq>=4")
        for seq, actor, kind, amount in ((4,2,"raise",597),(5,3,"call",591),(6,1,"call",591)):
            db.execute("INSERT INTO events VALUES(1,?,?,'preflop',?,?,?,?,'{}','imported')",
                (seq,actor,kind,amount,str(amount),"raise_to" if kind=="raise" else "incremental"))
        db.execute("UPDATE roster SET stack_start=600")
        def rows(cutoff="2026-01-02",source=""):
            return list(scan(None,GAME,cutoff,source,connection=db,exclude_hero=True))
        self.assertEqual(rows("2026-01-01T00:00:00Z"), [])
        self.assertEqual(rows(source="source"), [])
        # Zoom11 on the button called too, but is never an opponent observation.
        (row,) = rows()
        self.assertEqual(row["position"],"BB")
        self.assertTrue(row["certified171"])
        self.assertEqual((row["depth"],row["pot_at_call171"]), (bands(591,24,0,6)[1],618))
        self.assertEqual(jam171.band(591,618,24,6,False), (True,"large","high",False))
        for sql in ("stack_start=610 WHERE ordinal=2","stack_start=NULL WHERE ordinal=3"):
            db.execute("UPDATE roster SET " + sql)
            self.assertNotIn("certified171", rows()[0])
            db.execute("UPDATE roster SET stack_start=600")
