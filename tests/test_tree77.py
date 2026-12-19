"""Causal response calibration through the training tree, without client data."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import sqlite3

from poker_ai_pro import base73, g54_offline_tree as tree
from poker_ai_pro.history import store
from poker_ai_pro.history.response_models import HELD_OUT_SOURCES
from tests.spots55 import table


def history_db(record):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    store.migrate(db)
    replay = record["input_snapshot"]["replay"]
    sources = ["peers","personal_train","personal_test",
               replay["source_sha256"], next(iter(HELD_OUT_SOURCES))]
    for i, source in enumerate(sources,1):
        db.execute("INSERT INTO sources VALUES(?,?,?,'test','wepoker','2025-01-01')",
                   (i,str(i),source))
    names = ["Zoom11","peers","target","dealer"]
    players = {n:store.ensure_player(db,"wepoker",n) for n in names}
    replay["reviewed_player_ids"] = {"2":players["target"]}
    # The target is always observed folding. Other hands supply the peer
    # counterfactual. Equal-time and future records and held sources must not
    # alter the fit. The hero in the BB also has an observed response.
    for hand in range(1,29):
        day = "2025-12-%02d" % hand if hand<27 else "2026-01-%02d" % (hand-26)
        src = 1 if hand<=12 else 2 if hand<=20 else 3 if hand<=24 or hand>=27 else hand-21
        raw = json.dumps(dict(ended_utc=day+"T00:00:00Z"))
        db.execute("""INSERT INTO hands(id,source_id,external_key,content_hash,legacy_source,
                   sb,bb,mode,raw_json,review_status) VALUES(?,?,?,?,'test',3,6,'standard',?,'verified')""",
                   (hand,src,str(hand),"hash"+str(hand),raw))
        for ord_,name,pos in ((1,"dealer","BTN"),(2,"peers" if hand<=12 else "target","SB"),
                              (3,"Zoom11","BB")):
            db.execute("""INSERT INTO roster(hand_id,ordinal,observed_name,player_id,position,dealt,stack_start)
                          VALUES(?,?,?,?,?,1,600)""",(hand,ord_,name,players[name],pos))
        response = (2,"call",15) if hand<=12 else (2,"fold",None)
        for i,(seat,kind,amount) in enumerate(
                ((2,"blind",3),(3,"blind",6),(1,"raise",18),response,(3,"call",12)),1):
            db.execute("""INSERT INTO events VALUES(?,?,?,'preflop',?,?,?,?,'{}','imported')""",
                       (hand,i,seat,kind,amount,str(amount),"raise_to" if kind=="raise" else "incremental"))
    db.commit()
    db.execute("PRAGMA query_only=ON")
    return db


class TreeCalibration(TestCase):
    def test_exclude_self_current_source_held_and_future(self):
        record = table(3,"preflop")
        db = history_db(record)
        self.addCleanup(db.close)
        snap = SimpleNamespace(db=db,cutoff="2026-01-05T00:00:00Z", metadata=lambda: {})
        with patch.object(tree,"history_by_id",return_value={}) as view:
            result = base73.run(record,history_db="stub",profile_snapshot=snap,samples=80,refine=False)
        audit = result["baseline"]["calibration77"]
        self.assertEqual(audit["cutoff"],record["input_snapshot"]["replay"]["timestamp"])
        self.assertEqual(view.call_args.args[3],audit["cutoff"])
        self.assertGreater(audit["personal_uses"],0)
        self.assertEqual(audit["blended_uses"]+audit["generic_uses"],
                         sum(result["response_regimes"].values()))
        self.assertIsNone(audit["fallback_reason"])
        used = [r for r in result["history_responses"].values() if r["personal_weight"]]
        self.assertTrue(used)
        for row in used:
            self.assertEqual(row["seat"],2)
            self.assertEqual(row["personal"]["opportunities"],12)
            self.assertEqual(row["group"]["opportunities"],12)
            self.assertEqual(row["personal_validation"]["status"],"validated")
            self.assertEqual(row["personal_validation"]["holdout_hands"],4)
            self.assertAlmostEqual(row["prior_weight"]+row["net_group_weight"]+row["personal_weight"],1.)
            self.assertEqual(row["simulated_uses"],sum(r["uses"] for r in row["action_uses"]))
        self.assertEqual(audit["personal_uses"],sum(r["simulated_uses"] for r in used))
        snap.cutoff = "2025-12-24T00:00:00Z"
        with patch.object(tree,"history_by_id",return_value={}):
            earlier = base73.run(record,history_db="stub",profile_snapshot=snap,samples=80,refine=False)
        first = earlier["baseline"]["calibration77"]
        self.assertEqual(first["cutoff"],snap.cutoff)
        self.assertEqual(first["personal_uses"],0)
        self.assertTrue(any(r["personal_available_hands"]==11
                            for r in earlier["history_responses"].values()))

    def test_postflop_audit_per_action_and_fallback(self):
        r = table(3,"flop")
        base = base73.run(r,samples=100,refine=False)
        self.assertEqual(base["baseline"]["calibration77"]["fallback_reason"],"no_history")
        samples = [dict(seq=3,hand_id=i,street="flop",action="fold",position="BB",active=3,
                        prior_call=False,size="<=half",depth="<=100bb",player_id=11,
                        raise_number="first",source_sha256=str(i)) for i in range(36)]
        def run(rows):
            with (patch.object(tree,"history_by_id",return_value={}),
                  patch("poker_ai_pro.history.postscan67.scan",return_value=rows)):
                return base73.run(r,samples=100,refine=False,history_db="test")
        same = run([dict(x,street="turn") for x in samples])
        self.assertEqual(same["actions"],base["actions"])
        self.assertEqual(same["baseline"]["calibration77"]["fallback_reason"],"no_eligible_samples")
        warm = run(samples)
        audit = warm["baseline"]["calibration77"]
        self.assertGreater(audit["group_uses"],0)
        self.assertEqual(audit["personal_uses"],0)
        self.assertEqual(audit["bluff"]["rate"],None)
        self.assertNotEqual(warm["baseline"]["payoff"],base["baseline"]["payoff"])
        totals = Counter()
        for row in warm["history_responses"].values():
            self.assertEqual(row["personal_reason"],"identity_unconfirmed")
            self.assertEqual(row["model"],"calibration77")
            self.assertEqual(row["street"],"flop")
            for action in row["action_uses"]:
                if row["group_weight"]:
                    totals[action["action"]] += action["uses"]
        self.assertEqual(sum(totals.values()),audit["group_uses"])
        self.assertNotIn("ALL_IN",totals)
        json.dumps(warm["history_responses"],allow_nan=False)

    def test_only_known_showdowns_count_and_do_not_imply_bluff_rate(self):
        entries = [dict(hand_id=i,kind="showdown",cards=["2s","3s"]) for i in range(6)]
        entries[0]["kind"] = "voluntary"
        entries[1]["cards"] = ["2s","2s"]
        entries[2]["cards"] = None
        data = {5:dict(status="PASSED_TO_ENGINE",shows=entries,
                       modeled_reveals=[(i,"river","raise") for i in range(4)]
                                      +[(3,"river","bet"),(4,"turn","bet"),(5,"river","call")])}
        ev = tree._bluff_evidence("river",data,{5})
        self.assertEqual(ev,dict(showdown_aggression_hands=1,rate=None,reason="showdown_selection_bias"))
        self.assertEqual(tree._bluff_evidence("river",data,{8})["showdown_aggression_hands"],0)
