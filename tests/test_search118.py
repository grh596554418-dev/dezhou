import json
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro.search118 import search, assess, winner, TRAIN, candidates


class Search118(TestCase):
    def test_repeated_common_deals_and_independent_groups(self):
        with TemporaryDirectory() as ledger:
            q = search(100,4,bb=4,ledger=ledger)
            self.assertEqual(json.loads(json.dumps(q)),search(100,4,bb=4,ledger=ledger))
        self.assertEqual(q["stop_seed"],112)
        self.assertEqual([t["recipe"] for t in q["trials"]],candidates())
        self.assertEqual(q["trials"][0]["score"],0.)
        self.assertEqual(q["candidate"],q["trials"][q["selected"]]["recipe"])
        self.assertEqual(len(TRAIN),3)
        for t in q["trials"]:
            self.assertEqual([r["seed"] for r in t["groups"]],[100,104,108])
            self.assertEqual(t["score"],(t["mean_bb"]+t["worst_bb"])/2)

    def test_worst_group_cost_and_ties(self):
        def trial(values):
            return assess([dict(complete=1,incomplete=0,units=1,mean_bb=v) for v in values])
        rows = [trial([0,0,0]),trial([6,6,-4]),trial([1,1,1])]
        self.assertEqual(winner(rows),2)
        self.assertEqual(winner([rows[0]]*2),0)

    def test_squid_truncation_cannot_improve_search(self):
        with TemporaryDirectory() as ledger:
            q = search(99,1,squid=True,max_hands=1,ledger=ledger)
        self.assertFalse(q["training_complete"])
        self.assertEqual(q["selected"],0)
        self.assertTrue(all(t["score"] is None for t in q["trials"]))
