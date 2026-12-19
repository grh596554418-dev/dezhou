"""Suit-isomorphism regressions using real physical deals, no history database."""
from collections import Counter
from itertools import combinations
from unittest import TestCase

from poker_ai_pro.base73 import run
from poker_ai_pro.g54.poker_math.cards import DECK
from poker_ai_pro.pf_ranges import hand_class
from poker_ai_pro.preflop103 import deck_for
from poker_ai_pro.verify81 import verify
from tests.spots55 import _build


def evaluate(cards, *, multi=False, seed=31):
    record = (_build("weighted", 3, 3, "preflop", dict(preflop=[(1, 18), (2, 18)]))
              if multi else _build("cap", 2, 1, "preflop", {}, {1: 63, 2: 63}))
    record["input_snapshot"]["state"]["hero_cards"] = list(cards)
    q = run(record, refine=False, samples=400 if multi else 160, seed=seed)
    baseline = q["baseline"]
    if verify(q, snapshot=record["input_snapshot"])["status"] != "verified":
        raise AssertionError("evaluation did not verify against actual cards")
    return dict(actions=[(r["action"], r["target"], r["total_ev"], r["policy_weight"])
                         for r in q["actions"]],
                payoff=baseline["payoff"], sampling=baseline.get("sampling"),
                ranges=q["ranges"], recommendation=q["recommendation"])


class Preflop103(TestCase):
    def test_all_deals_are_bijections_and_equivalent_by_global_permutation(self):
        seen = {}
        for hand in combinations(DECK, 2):
            deck = deck_for(hand)
            self.assertEqual((len(deck), set(deck)), (50, set(DECK)-set(hand)))
            self.assertEqual(deck, deck_for(hand[::-1]))
            first, first_deck = seen.setdefault(hand_class(hand), (hand, deck))
            mapping = {a[1]: b[1] for a, b in zip(first_deck, deck)}
            self.assertEqual(len(set(mapping.values())), 4)
            def translate(cards):
                return tuple(c[0]+mapping[c[1]] for c in cards)
            self.assertEqual(translate(first_deck), deck)
            self.assertEqual(set(translate(first)), set(hand))
        self.assertEqual(len(seen), 169)

    def test_physical_blockers_and_suitedness(self):
        for hero, expected in [(("Ah","Qh"), (3,3,6)), (("Ah","Qc"), (3,2,7)),
                               (("Ac","Ad"), (1,2,6)), (("7h","2c"), (6,4,12))]:
            counts = Counter(map(hand_class, combinations(deck_for(hero), 2)))
            self.assertEqual((sum(counts.values()),len(counts)), (1225,169))
            self.assertEqual(tuple(counts[c] for c in ("AA","AQs","AQo")), expected)

    def test_iid_equivalence_including_duplicate_ranks(self):
        for left,right in [(("Ad","Qd"),("Qc","Ac")), (("Ah","Qc"),("Ac","Qh")),
                           (("Ah","As"),("Ac","Ad"))]:
            self.assertEqual(evaluate(left), evaluate(right))
        self.assertNotEqual(evaluate(("Ad","Qd"))["actions"],
                            evaluate(("Ad","Qd"),seed=32)["actions"])

    def test_weighted_multiway_grouped_equivalence(self):
        left = evaluate(("Ks","Td"), multi=True)
        self.assertEqual(left["sampling"]["method"], "randomized_latin_hypercube")
        self.assertEqual(len(left["ranges"]), 2)
        self.assertTrue(all(r["route"] for r in left["ranges"].values()))
        self.assertEqual(left, evaluate(("Th","Kc"), multi=True))
