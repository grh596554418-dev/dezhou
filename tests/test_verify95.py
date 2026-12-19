"""Verify game-specific payments independently of the reported EV components."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from coverage73 import classic, small
from poker_ai_pro.base73 import run
from poker_ai_pro.verify81 import verify
from tests.spots55 import table
from tests.test_participation86 import sample, frame
from tests.test_squid79 import closed
from tests.test_verify81 import mixed


class Verify95(TestCase):
    def check(self, record, exact=False):
        q = run(record) if exact else run(record, refine=False, samples=24)
        # Logs with stringified seat keys must bind to the same input.
        q = json.loads(json.dumps(q))
        result = verify(q, snapshot=record["input_snapshot"])
        self.assertEqual(result["status"], "verified", result)
        evidence = result["ev95"]
        self.assertEqual(evidence["game"], record["input_snapshot"]["replay"]["game"])
        self.assertEqual(evidence["method"], "conditional_enumeration" if exact else "sampled_main_pot")
        row = q["actions"][evidence["leader_policy"]]
        for metric in ("chip", "total"):
            values = [r[metric+"_ev"] for r in q["actions"]]
            self.assertAlmostEqual(evidence[metric+"_gap"], max(values)-row[metric+"_ev"])
        return q

    def reject(self, q):
        audit = verify(q)
        self.assertEqual((audit["status"], audit["reason"]), ("rejected", "settlement95"))

    def test_balanced_counterfeit_components_and_missing_evidence(self):
        for r, exact in [(table(3, "flop"), False), (classic("turn", 2), False),
                         (small(classic("flop", 3)), False), (closed(False), True)]:
            q = self.check(r, exact)
            wrong = deepcopy(q)
            wrong["actions"][-1]["squid_ev"] += 1
            wrong["actions"][-1]["chip_ev"] -= 1
            self.reject(wrong)
            wrong = deepcopy(q)
            del wrong["baseline"]["settlement95"]
            self.reject(wrong)
            swapped = deepcopy(q)
            facts = swapped["baseline"]["settlement95"]
            facts["game"] = "standard" if facts["game"]=="classic-squid" else "classic-squid"
            self.reject(swapped)
            other = deepcopy(r["input_snapshot"])
            other["state"]["pot"] += 1
            self.assertEqual(verify(q, snapshot=other)["reason"], "settlement95")

    def test_payment_ownership_and_sampling_counts(self):
        q = self.check(classic("flop", 3))
        base = q["baseline"]
        # Neither the simulation's transfer routine nor its existing audit is rerun.
        with patch("poker_ai_pro.base73.transfer", side_effect=AssertionError), \
                patch("poker_ai_pro.squid_audit79.audit_round", side_effect=AssertionError):
            self.assertEqual(verify(q)["ev95"]["status"], "verified")
        for path in (("squid79","payment_per_winner"), ("squid79","payer_swing"),
                     ("squid79","payer_cost"), ("squid79","remaining"),
                     ("squid79","rows",0,"payer",0), ("squid79","reference","holder_win"),
                     ("squid79","rows",1,"audit","transfer",2),
                     ("squid79","rows",1,"delta",1), ("squid79","rows",1,"break_even_extra",2),
                     ("squid86","remaining"), ("settlement95","remaining"),
                     ("settlement95","counts",1,0), ("settlement95","reference_counts",2)):
            with self.subTest(path=path):
                other = deepcopy(q)
                obj = other["baseline"]
                for item in path[:-1]:
                    obj = obj[item]
                obj[path[-1]] += 1
                self.reject(other)
        base["settlement95"]["owners"][0] = "unknown"
        self.reject(q)

    def test_all_held_and_split_river(self):
        r = classic("river", 3)
        facts = r["input_snapshot"]
        hero = facts["replay"]["hero_seat"]
        owners = facts["state"]["squid_owners"]
        if owners[hero-1] != "present":
            owners[hero-1] = "present"
            facts["state"]["squid_remaining"] -= 1
        q = self.check(r)
        self.assertTrue(all(row["squid_ev"]==0 for row in q["actions"]))
        q = self.check(closed(True), exact=True)
        q["enumeration"]["outcomes"] = {"win":.5, "tie":.5, "loss":0.}
        self.reject(q)

    def test_eight_dealt_keeps_the_ninth_holder_out_of_the_pot(self):
        r = sample()
        frame(r, 2, frame(r, 1))
        q = self.check(r)
        self.assertEqual(q["baseline"]["settlement95"]["round86"]["seat"], 9)
        q["baseline"]["squid86"]["digest"] = "a"*64
        self.reject(q)

    def test_legacy_and_blocked(self):
        self.assertNotIn("ev95", verify(mixed()))
        self.assertEqual(verify(mixed(), snapshot={})["status"], "rejected")
        q = self.check(table(3, "flop"))
        q["baseline"].pop("settlement95")
        q["baseline"].pop("settlement_schema")
        q["baseline"]["panel_version"] = 95
        self.reject(q)
        r = closed(False)
        r["input_snapshot"]["state"]["squid_owners"] = None
        self.assertEqual(verify(run(r), snapshot=r["input_snapshot"])["reason"], "blocked")
