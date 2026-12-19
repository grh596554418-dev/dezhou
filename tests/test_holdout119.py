import json
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.search118 import search, reserve
from poker_ai_pro.holdout119 import evaluate, _decision, MIN_PAIRS


class Holdout119(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ledger = tmp.name
        self.training = search(100,2,ledger=tmp.name)

    def test_separate_opponents_frozen_recipe_and_replay(self):
        record = json.loads(json.dumps(self.training))
        q = evaluate(record,106,2,ledger=self.ledger)
        self.assertEqual(q,evaluate(self.training,106,2,ledger=self.ledger))
        self.assertFalse(q["accepted"])
        self.assertIn("insufficient_pairs",q["reasons"])
        self.assertEqual(q["candidate"],record["candidate"])
        used = {s for g in record["trials"][0]["groups"] for s in g["others"]}
        self.assertFalse(any(used.intersection(g["others"]) for g in q["groups"]))
        record["candidate"]["tightness"] += .01
        with self.assertRaises(ValueError):
            evaluate(record,120,2,ledger=self.ledger)

    def test_interval_conflicts_in_both_directions(self):
        other = search(40,2,ledger=self.ledger)
        evaluate(self.training,200,2,ledger=self.ledger)
        for training,seed in [(self.training,105),(self.training,95),(self.training,45),
                              (other,200),(self.training,201)]:
            with self.assertRaises(ValueError):
                evaluate(training,seed,2,ledger=self.ledger)
        with self.assertRaises(ValueError):
            search(205,2,ledger=self.ledger)

    def test_concurrent_overlapping_reservations(self):
        def attempt(i):
            try:
                reserve(self.ledger,"holdout",500+i,600+i,str(i))
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(pool.map(attempt,range(8))),1)

    def test_decision_limits(self):
        good = dict(mean_bb=.5,se=.1,complete=MIN_PAIRS,incomplete=0)
        self.assertEqual(_decision([good]*3)[2],[])
        for changes,reason in [(dict(mean_bb=-.01),"negative_group"),
                               (dict(incomplete=1),"incomplete_pairs"),
                               (dict(complete=MIN_PAIRS-1),"insufficient_pairs"),
                               (dict(se=1),"no_positive_lower_bound")]:
            self.assertIn(reason,_decision([good,good,dict(good,**changes)])[2])

    def test_censored_squid_pairs_rejected(self):
        t = search(30,1,squid=True,max_hands=1,ledger=self.ledger)
        q = evaluate(t,50,1,ledger=self.ledger)
        self.assertIsNone(q["mean_bb"])
        self.assertIn("incomplete_training",q["reasons"])
        self.assertIn("incomplete_pairs",q["reasons"])
        self.assertFalse(q["accepted"])
