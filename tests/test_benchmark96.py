"""Report-only checks. The probe subcommand separately exercises the offline worker."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import benchmark96 as bench


class Benchmark96(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = bench.load(bench.SOURCE)

    def test_frozen_groups_and_reasons(self):
        b = bench.baseline()
        self.assertEqual(b["summary"]["groups"], 110)
        self.assertEqual(b["summary"]["frames"], 407)
        self.assertEqual(b["summary"]["levels"], {"B":81, "blocked":29})
        self.assertEqual(len(set(b["focus_keys"])), 41)
        self.assertEqual(b["focus_summary"]["categories"], {bench.HIGH:41})
        self.assertEqual(b["summary"]["signals"]["sampling_overlap"], 65)
        self.assertEqual(b["summary"]["signals"]["scenario.action"], 30)
        self.assertEqual(b["summary"]["signals"]["scenario.size"], 5)
        self.assertEqual(b["summary"]["chip_total_disagree"], 26)
        self.assertEqual(b["summary"]["policy_total_disagree"], 29)
        self.assertEqual(b["rejected"][0][:2], ["b", 4931])
        self.assertIn("a312", b["focus_keys"])
        self.assertEqual(b["groups_sha256"], bench.fingerprint(b["runs"]))

    def test_reordered_report_matches_by_group(self):
        data = deepcopy(self.source)
        data["runs"].reverse()
        data["version"] += 1
        previous = bench.fingerprint(data)
        report = bench.compare(data)
        self.assertEqual(previous, bench.fingerprint(data))
        self.assertEqual(report["changes"]["choices"], {"still_blocked":29, "same":81})
        self.assertFalse(report["changes"]["payoff_changes"])
        self.assertEqual(report["frozen_high"]["choices"], {"same":41})
        self.assertFalse(report["newly_high"])

    def test_action_size_and_classification_keep_the_original_subset(self):
        data = deepcopy(self.source)
        lookup = {bench.key(r):r for r in data["runs"]}
        size, change = lookup["a312"], lookup["a401"]
        size["first"] = size["displayed"][0] = ["RAISE", 51]
        change["first"] = change["displayed"][0] = ["CALL", 6]
        size["confidence"]["label"] = bench.MIXED
        size["payoff_sha"] = "a"*64
        size["n"] += 400
        result = bench.compare(data)
        self.assertEqual(result["changes"]["choices"]["size"], 1)
        self.assertEqual(result["changes"]["choices"]["action"], 1)
        self.assertEqual(result["changes"]["payoff_changes"], 1)
        self.assertEqual(result["frozen_high"]["groups"], 41)
        self.assertEqual(result["frozen_high_summary"]["categories"][bench.MIXED], 1)
        self.assertEqual(result["frozen_high"]["sample_count_changes"], 1)

    def test_report_corruption_or_different_decision_is_rejected(self):
        for field, replacement in (("history_sha", "a"*64), ("valid_frames", 406), ("rejected", []),
                                   ("lp_checked", 80), ("verification", {}), ("log_verified", 109)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bench.compare(dict(self.source, **{field:replacement}))
        for corrupt in (lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                        lambda rows: rows[1].update(input="e"*64),
                        lambda rows: rows[1].update(first_input="f"*64),
                        lambda rows: rows[1].update(seed=79),
                        lambda rows: rows[1].update(last_capture_ns=42),
                        lambda rows: rows[1].update(log_verified=False),
                        lambda rows: rows[1].update(first=["CALL", 3]),
                        lambda rows: rows[1].update(lp_error=float("nan")),
                        lambda rows: rows[1]["verify81"].pop("ev95"),
                        lambda rows: rows[1]["verify81"]["ev95"].update(leader_policy=99),
                        lambda rows: rows[1]["verify81"].update(status="rejected"),
                        lambda rows: rows[1]["confidence"].update(effective_samples=-1),
                        lambda rows: rows[0].update(displayed=[["CHECK", 0]])):
            data = deepcopy(self.source)
            corrupt(data["runs"])
            with self.subTest(change=corrupt), self.assertRaises(ValueError):
                bench.compare(data)

    def test_edited_baseline_even_with_recomputed_checksum_is_rejected(self):
        b = bench.baseline()
        b["runs"][0]["street"] = "river"
        b["groups_sha256"] = bench.fingerprint(b["runs"])
        with patch.object(bench, "load", return_value=b), self.assertRaises(ValueError):
            bench.baseline()
        with self.assertRaises(ValueError):
            bench.save(bench.SOURCE, {})
