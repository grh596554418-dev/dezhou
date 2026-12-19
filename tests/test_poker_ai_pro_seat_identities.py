from dataclasses import replace
from argparse import Namespace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from poker_ai_pro.history.store import transaction
from poker_ai_pro.observation import Field, Observation
from poker_ai_pro.offline_review import demo
from poker_ai_pro.offline_review.identities import HistoryDirectory, SeatIdentities
from poker_ai_pro.offline_review.panel import Panel, panel_payload
from poker_ai_pro.offline_review.review import review_frame, with_history
from poker_ai_pro.state import StateTracker, TableState


SIGNATURE = bytes(range(120)).hex()
OTHER = bytes(reversed(range(120))).hex()


class SeatIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"history.sqlite"
        with transaction(self.path) as db:
            db.execute("INSERT INTO sources VALUES(1,'fixture','hash','test','wepoker','now')")
            db.executemany("INSERT INTO players VALUES(?,'wepoker',?)", [(1, "Matched"), (2, "Correct")])
            for hand in range(1, 6):
                db.execute("""INSERT INTO hands(id,source_id,external_key,content_hash,raw_json,sb,bb,mode,review_status)
                            VALUES(?,1,?,'hash','{}',3,6,'classic_squid',?)""",
                           (hand, str(hand), "pending" if hand == 4 else "verified"))
                player = 1 if hand == 5 else 2
                db.execute("INSERT INTO roster(hand_id,ordinal,player_id,observed_name,seat,dealt) VALUES(?,2,?,'x',2,1)",
                           (hand, player))
                db.execute("INSERT INTO preflop_opportunities VALUES(?,2,?,0)", (hand, int(hand == 5)))
            db.execute("""INSERT INTO duplicate_reviews(first_hand,second_hand,status,canonical_hand,reason)
                        VALUES(2,3,'confirmed',2,'fixture')""")
        self.directory = HistoryDirectory(self.path)
        self.identity = SeatIdentities(self.directory)

    def frame(self, raw="Matched", signature=SIGNATURE, table="SYNTHETIC", occupied=True):
        return Observation("f", "source", 1, "H5",
                           {"table_id": Field(table, .99), "seat.2.name": Field(raw, .99),
                            "seat.2.occupied": Field(occupied, .99),
                            "seat.2.avatar_signature": Field(signature, .99)})

    def test_match_new_correction_undo_and_occupant_change(self):
        self.identity.update(self.frame())
        self.assertEqual(self.identity.rows()[1].display, "Matched（1手）")
        self.identity.update(self.frame("Unregistered"))
        self.assertEqual(self.identity.rows()[1].status, "pending")
        self.identity.change(2, new_name="Unregistered")
        self.assertEqual(self.identity.rows()[1].display, "Unregistered（0手）")
        self.identity.undo(2)
        self.identity.update(self.frame("Corret"))
        self.assertEqual(self.directory.search("Corret")[0][0], 2)
        self.identity.change(2, 2)
        self.assertEqual(self.identity.rows()[1].display, "Correct（2手）")
        self.identity.undo(2)
        self.assertEqual(self.identity.rows()[1].status, "pending")
        self.identity.change(2, 2)
        self.identity.update(self.frame(None, signature=None))
        self.assertEqual(self.identity.rows()[1].status, "pending")
        self.identity.update(self.frame("Corret"))
        self.assertTrue(self.identity.rows()[1].manual)
        self.identity.update(self.frame("Unreadable OCR change"))
        self.assertTrue(self.identity.rows()[1].manual)
        self.identity.update(self.frame("Corret", OTHER))
        self.assertEqual(self.identity.rows()[1].status, "pending")
        self.identity.change(2, 2)
        self.identity.update(self.frame("Corret", OTHER, table="2"))
        self.assertFalse(self.identity.rows()[1].manual)
        self.identity.change(2, 2)
        self.identity.update(self.frame(occupied=False))
        self.assertEqual(self.identity.rows()[1].status, "empty")

    def test_alias_reloads_and_uses_exact_existing_profile(self):
        self.directory.save_alias("Other alias", 2, {"frame": "f", "seat": 2})
        other = SeatIdentities(HistoryDirectory(self.path))
        other.update(self.frame("Other alias", table="different"))
        self.assertEqual(other.rows()[1].display, "Correct（2手）")
        self.assertFalse(other.rows()[1].manual)
        with self.assertRaises(ValueError):
            self.directory.save_alias("Matched", 2, {"frame": "f"})

    def test_cross_street_uses_only_completed_history_before_decision(self):
        from poker_ai_pro.offline_review.ranges import RouteAction, estimate_ranges

        with transaction(self.path) as db:
            db.execute("""UPDATE hands SET raw_json='{"ended_utc":"2026-12-02T00:00:00Z"}'
                          WHERE id IN (1,4,5)""")
            db.execute("""UPDATE hands SET raw_json='{"ended_utc":"2026-12-04T00:00:00Z"}' WHERE id=2""")
        group = {"decision_utc": "2026-12-03T00:00:00Z", "sb": 3, "bb": 6, "mode": "classic_squid"}
        self.assertIsNone(self.directory.prior_at(1, group, "hash"))
        self.identity.update(self.frame())
        route = (RouteAction("preflop", 2, "call", 3, 15),)
        support = {2: {("As", "Ad"), ("8c", "6c")}}

        def posterior():
            player = self.identity.rows()[1].player
            prior = self.directory.prior_at(player, group, "other")
            self.assertEqual(prior["vpip"][1], 1)
            return estimate_ranges(("Td", "Jd"), (), [2], route, {2: prior}, support)[0]

        before = posterior()
        self.identity.change(2, 2)
        self.assertNotEqual(before, posterior())
        self.identity.undo(2)
        self.assertEqual(before, posterior())

    def test_confirming_identity_can_reverse_current_offline_ranking(self):
        tracker = StateTracker()
        tracker.apply(demo.observation(0, 0))
        frame = demo.observation(1, 100_000_000)
        state = tracker.apply(frame)
        self.identity.update(self.frame("Corret"))
        scenario = demo.scenario()
        scenario["history_calibration"] = {"seat": 2, "sb": 3, "bb": 6, "mode": "classic_squid",
                                           "metric": "VPIP", "minimum_opportunities": 1,
                                           "candidates": {"call": {"win": "yes", "lose": "no"}}}

        def result():
            updated, data = with_history(scenario, self.identity.rows(), self.directory)
            review = review_frame(frame, state, updated, source_hash="synthetic", index=1, received_ns=5, now_ns=6)
            return replace(review, references=data)

        self.assertEqual(result().candidates[0], ("call",))
        self.identity.change(2, 2)
        review = result()
        self.assertEqual(review.candidates[0], ("fold",))
        payload = panel_payload(frame, state, review, self.identity.rows())
        self.assertEqual(payload["table_readings"]["seats"][1]["reference"]["samples"], 2)
        self.identity.undo(2)
        self.assertEqual(result().candidates[0], ("call",))

    def test_missing_and_conflicting_amounts_preserve_raw_values_and_frame(self):
        frame = self.frame()
        frame.fields["seat.2.bet"] = Field(reason="seat_amount_unreconciled")
        frame.fields["seat.2.bet_candidate"] = Field(36, .79)
        from poker_ai_pro.offline_review.review import Review
        payload = panel_payload(frame, TableState(1, "amount_unconfirmed"), Review("amount_unconfirmed"))
        row = payload["table_readings"]["seats"][1]["bet"]
        self.assertEqual((row["status"], row["value"], row["candidate"]["value"], row["frame"]),
                         ("conflict", None, 36, "f"))

    @unittest.skipUnless(os.environ.get("POKER_TEST_TK") == "1", "requires a graphical Tk desktop")
    def test_play_button_drives_every_frame_until_end(self):
        import tkinter as tk

        root = tk.Tk()
        panel = Panel(root, Namespace(demo=True, identity_db=self.path), demo.scenario(), "synthetic")
        self.addCleanup(panel.close)

        def check():
            if panel.done:
                root.quit()
            else:
                root.after(25, check)

        root.after(5000, root.quit)
        root.after(25, check)
        panel.play_button.invoke()
        root.mainloop()
        self.assertTrue(panel.done)
        self.assertEqual([row["index"] for row in panel.latency], [0, 1, 2, 3])
        self.assertEqual([row["ranking_visible"] for row in panel.latency], [False, True, False, False])

    @unittest.skipUnless(os.environ.get("POKER_TEST_TK") == "1", "requires a graphical Tk desktop")
    def test_mapped_table_readout_and_editor_buttons(self):
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        panel = Panel(root, Namespace(demo=True, identity_db=self.path), demo.scenario(), "synthetic")
        self.addCleanup(panel.close)
        root.update()
        self.assertTrue(panel.advance())
        self.assertTrue(panel.advance())
        self.assertEqual(panel.readouts.values[1][1].get(), "12（可疑）")
        self.assertIn("基于当前读数", panel.readouts.advice.get())
        self.assertIn("跟注金额 12", panel.readouts.advice.get())
        self.assertTrue(panel.advance())
        self.assertEqual(panel.readouts.values[1][1].get(), "待确认")
        self.assertIn("缺项", panel.readouts.advice.get())
        self.assertIn("2号位下注、跟注金额", panel.readouts.advice.get())
        self.assertFalse(panel.latest["analysis"]["ranking_visible"])
        self.assertIsNone(panel.latest["status"]["call_cost"])

        def widgets(parent, cls):
            return [child for item in parent.winfo_children()
                    for child in ([item] if isinstance(item, cls) else widgets(item, cls))]

        def render(raw, signature=SIGNATURE, table="SYNTHETIC"):
            observation = demo.observation(1, 100_000_000)
            observation = replace(observation, fields=observation.fields | self.frame(raw, signature, table).fields)
            tracker = StateTracker()
            tracker.apply(replace(observation, capture_ns=0))
            state = tracker.apply(observation)
            panel.identities.update(observation)
            panel.review_input = (observation, state, 1, (831, 1475))
            panel.refresh_identity()
            root.update()

        def edit(query=None, alias=None):
            panel.readouts.buttons[1].invoke()
            root.update()
            dialog, = widgets(root, tk.Toplevel)
            entries = widgets(dialog, ttk.Entry)
            if query:
                entries[0].delete(0, "end")
                entries[0].insert(0, query)
            if alias:
                entries[1].insert(0, alias)
            listing, = widgets(dialog, tk.Listbox)
            if listing.size():
                listing.selection_set(0)
            return {button.cget("text"): button for button in widgets(dialog, ttk.Button)}

        label = panel.readouts.values[1][0]
        render("Matched")
        self.assertTrue(panel.readouts.frame.winfo_ismapped())
        self.assertIn("Matched（1手）", label.get())
        self.assertIn("总底池 30", panel.readouts.head.get())
        render("Unregistered")
        edit("Unregistered")["确认为新对手"].invoke()
        self.assertEqual(label.get(), "Unregistered（0手）")
        edit()["撤销纠正"].invoke()
        self.assertIn("待确认", label.get())
        render("Corret")
        panel.scenario["history_calibration"] = {"seat": 2, "sb": 3, "bb": 6, "mode": "classic_squid",
                                                "metric": "vpip", "minimum_opportunities": 1,
                                                "candidates": {"call": {"win": "yes", "lose": "no"}}}
        edit("Correct")["仅本座确认"].invoke()
        self.assertEqual(label.get(), "Correct（2手）")
        self.assertEqual(panel.latest["analysis"]["candidate_order"][0], ("fold",))
        selected = panel.latest["table_readings"]["seats"][1]
        self.assertEqual((selected["identity"].name, selected["reference"]["player"]), ("Correct", "Correct"))
        self.assertEqual(selected["name"]["raw"]["value"], "Corret")
        self.assertIn("2 样本", panel.readouts.values[1][-1].get())
        edit()["撤销纠正"].invoke()
        self.assertEqual(panel.latest["analysis"]["candidate_order"][0], ("call",))
        edit("Correct")["仅本座确认"].invoke()
        render("Corret", OTHER)
        self.assertIn("待确认", label.get())
        with patch("poker_ai_pro.offline_review.readouts.messagebox.askyesno", return_value=True):
            edit("Correct", "Corret")["保存为已确认别名"].invoke()
        render("Corret", OTHER, table="NEXT")
        self.assertEqual(label.get(), "Correct（2手）")
        self.assertFalse(panel.identities.rows()[1].manual)
