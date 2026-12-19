"""Seat binding, public action evidence and leakage checks for the training path."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, g54_offline_tree as tree
from poker_ai_pro.g54_conditioning import history_by_id
from poker_ai_pro.history.action_profiles import observed_positions, positions
from poker_ai_pro.range94 import positions_for_history, reviewed_ids
from tests.spots55 import _build, table
from tests.test_tree77 import history_db


class Context94(TestCase):
    def test_non_full_table_and_button_are_identical_to_history_coordinate_system(self):
        for order in ((4, 9), (9,7,6,3), (8,6,5,4,3,2,1)):
            rows = [dict(ordinal=s, seat=s) for s in order]
            for button in order:
                expected = positions(rows, button)
                self.assertEqual(positions_for_history(button, order), expected)
                if len(order) == 2:
                    self.assertEqual(expected[button], "BTN/SB")
        posts = [dict(kind="blind", roster_ordinal=i) for i in (4,9)]
        short = [dict(ordinal=4, seat=4),dict(ordinal=9, seat=9)]
        self.assertEqual(observed_positions(short,4,posts), {4:"BTN/SB",9:"BB"})
        self.assertIsNone(observed_positions(short,9,posts))
        self.assertIsNone(observed_positions(short,7,posts))
        self.assertIsNone(observed_positions([short[0],dict(short[1],seat=4)],4,posts))

    def test_heads_up_first_preflop_then_last_postflop(self):
        r = table(2,"turn")
        q = base73.run(r,refine=False,samples=4)
        audit = q["ranges"][1]
        self.assertEqual(audit["history_position"],"BTN/SB")
        first, flop = [step["context94"] for step in audit["route"]]
        self.assertEqual((first["button"],first["small_blind"],first["big_blind"]),(1,1,2))
        self.assertEqual((first["pending"],first["amount_due"]),([1,2],3))
        self.assertEqual((flop["pending"],flop["closes_if_passive"]),([1],True))
        self.assertIsNone(flop["effective_after_call"])

    def test_training_profile_and_response_lookup_both_use_heads_up_position(self):
        r = table(2, "flop")
        r["input_snapshot"]["replay"]["reviewed_player_ids"] = {"1":17}
        evidence = {17: dict(status="PASSED_TO_ENGINE", opportunities=(), modeled_reveals=[])}
        with (patch.object(tree, "history_by_id", return_value=evidence),
              patch("poker_ai_pro.g54_conditioning.calibrated_tendency",return_value=None) as model,
              patch("poker_ai_pro.history.postscan67.scan", return_value=[])):
            base73.run(r,history_db="stub",refine=False,samples=4)
        self.assertEqual(model.call_args_list[0].args[2], "BTN/SB")

    def test_short_call_does_not_measure_the_price_of_an_inaccessible_side_pot(self):
        lines = dict(preflop=[(4,18),(1,18),(2,18),(3,18)],
                     flop=[(2,30),(3,30),(4,None),(1,30)], turn=[(2,100),(3,20)])
        r = _build("short",4,1,"turn",lines,{3:71})
        q = base73.run(r,refine=False,samples=4)
        c = q["ranges"][3]["route"][-1]["context94"]
        self.assertEqual((c["matched_increase"],c["amount_due"],c["before_increase"]),(20,20,174))
        self.assertEqual((c["contestable_before"],c["effective_after_call"]),(194,0))
        self.assertEqual((c["pending"],c["history_position"]),([3,1],"BB"))

    def test_malformed_links_never_personalize_the_posterior(self):
        for ids in ({"2":True}, {"2":0}, {"2":"17"}, {"2":17,"3":17}, {"2":17,2:23}):
            values, rejected = reviewed_ids({"reviewed_player_ids":ids},[1,2,3])
            self.assertNotIn(2,values)
            self.assertIn(2,rejected)
        r = table(3, "preflop")
        p = r["input_snapshot"]["replay"]
        p["reviewed_player_ids"] = {"2":17,"3":38}
        p["history_evidence"] = {"2":dict(player_id=38)}
        with (patch.object(tree,"history_by_id",return_value={}) as lookup, patch.object(tree,"scan",return_value=[])):
            q = base73.run(r,history_db="stub",refine=False,samples=4)
        self.assertEqual(lookup.call_args.args[1], {38})
        self.assertIsNone(q["ranges"][2]["player_id"])
        self.assertEqual(q["ranges"][2]["profile_status"], "IDENTITY_CONFLICT")
        self.assertEqual(q["ranges"][3]["player_id"],38)


    def test_known_hero_or_missing_database_identity_cannot_be_an_opponent(self):
        r = table(3,"preflop")
        r["input_snapshot"]["replay"]["reviewed_player_ids"] = {"2":7,"3":8}
        bad = {7:dict(canonical_name="Zoom11"), 8:dict(status="PLAYER_ID_NOT_FOUND")}
        with (patch.object(tree,"history_by_id",return_value=bad), patch.object(tree,"scan",return_value=[])):
            result = base73.run(r,history_db="stub",refine=False,samples=4)
        for seat in (2,3):
            self.assertIsNone(result["ranges"][seat]["player_id"])
            self.assertEqual(result["ranges"][seat]["identity_issue"], "unverified_opponent")


class Observed94(TestCase):
    def test_legacy_no_amount_only_on_passive_actions_and_bad_wager_is_not_retyped(self):
        from poker_ai_pro.offline_review import profile77
        record = table(3, "preflop")
        db = history_db(record)
        self.addCleanup(db.close)
        replay = record["input_snapshot"]["replay"]
        snap = SimpleNamespace(db=db,cutoff=replay["timestamp"],metadata=lambda:{})
        def result():
            return base73.run(record,history_db="memory",profile_snapshot=snap,refine=False,samples=20)
        self.assertEqual(result()["ranges"][2]["profile_status"], "PASSED_TO_ENGINE")
        db.execute("PRAGMA query_only=OFF")
        db.execute("UPDATE events SET raw_amount='None' WHERE hand_id=15 AND kind='raise'")
        db.commit()
        q = result()
        self.assertEqual(q["ranges"][2]["profile_status"], "PROFILE_PARSE_ERROR")
        self.assertFalse(q["ranges"][2]["calibrated_models"])
        self.assertEqual(q["ranges"][2]["player_id"], 3)
        self.assertIn("解析失败",profile77.build(q)["detail"])

    def test_cutoff_same_source_game_and_inferred_actions_stay_out(self):
        record = table(3, "preflop")
        db = history_db(record)
        self.addCleanup(db.close)
        p = record["input_snapshot"]["replay"]
        db.execute("PRAGMA query_only=OFF")
        db.execute("UPDATE events SET raw_amount='null' WHERE raw_amount='None'")
        db.commit()

        def profile(cutoff=p["timestamp"], mode="standard"):
            return history_by_id("memory", {3}, (3,6,mode), cutoff, p["source_sha256"],
                                 connection=db,sizing76=True)[3]

        initial = profile()
        self.assertEqual(initial["reviewed_records"],12)
        self.assertEqual(profile("2025-12-22T00:00:00Z")["reviewed_records"],9)
        self.assertEqual(profile(mode="classic_squid")["reviewed_records"],0)
        db.execute("UPDATE events SET provenance='inferred' WHERE hand_id=15 AND seq=4")
        db.execute("UPDATE roster SET position=NULL WHERE hand_id=16 AND ordinal=1")
        db.execute("UPDATE roster SET position='BB' WHERE hand_id=17 AND ordinal=1")
        db.commit()
        db.execute("PRAGMA query_only=ON")
        valid = profile()
        self.assertEqual(valid["eligible_records"],9)
        self.assertIn(("vpip", None, 0, 9),valid["opportunities"])
        snap = SimpleNamespace(db=db,cutoff=p["timestamp"],metadata=lambda:{})
        result = base73.run(record,history_db="memory",profile_snapshot=snap,refine=False,samples=20)
        self.assertFalse(result["ranges"][2]["calibrated_models"])
        self.assertFalse(result["baseline"]["calibration77"]["personal_uses"])
