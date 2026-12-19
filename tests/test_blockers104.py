"""Independent enumeration checks for two opponents after action filtering."""
from collections import Counter
from itertools import accumulate, combinations
from math import isclose
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import base73, blockers104, g54_offline_tree as tree
from tests.spots55 import table


def _case(combos, x, y):
    scores = {hand:i % 3 for i,hand in enumerate(combos)}
    proposals, audit = [], {}
    for seat, weights in enumerate((x,y)):
        proposals.append((seat,tuple(accumulate(weights)),sum(weights)))
        mass = Counter()
        for hand,weight in zip(combos,weights):
            mass[scores[hand]] += weight/sum(weights)
        audit[seat] = dict(updated_mass=mass)
    return blockers104.condition(proposals,combos,scores,audit), audit


def acceptance104():
    """No database, no stochastic tolerances. Enumerate ordered physical deals."""
    combos = tuple(combinations(("Ah","As","Kh","Ks","Th","Ts"),2))
    x = [5,4,0,1,2,1,2,0,0,1,0,1,0,0,0]
    y = [6,3,1,0,0,0,0,0,2,1,0,1,0,0,0]
    sampler,audit = _case(combos,x,y)
    expected = {(a,b):wx*wy for a,wx in zip(combos,x) for b,wy in zip(combos,y)
                if wx and wy and set(a).isdisjoint(b)}
    total = sum(expected.values())
    if sampler is None:
        raise AssertionError("Narrow pair requires direct sampling")
    for seat in (0,1):
        row = audit[seat]["joint104"]
        if not isclose(row["compatible_probability"],total/(sum(x)*sum(y))):
            raise AssertionError("Wrong acceptance probability")
        for tier,mass in enumerate(row["after_mass"]):
            truth = sum(w for pair,w in expected.items() if combos.index(pair[seat])%3==tier)
            if not isclose(mass,truth/total):
                raise AssertionError("Incorrect blocker marginal")
    # Each first-seat ticket belongs to one physical combo. Subdivide its
    # quantile into all compatible second-seat tickets, adding their fractions.
    actual = Counter()
    for i in range(total):
        u = (i+.5)/total
        first = sampler.draw(u,0.)[0]
        tickets = sum(w for b,w in zip(combos,y) if set(first).isdisjoint(b))
        for j in range(tickets):
            deal = sampler.draw(u,(j+.5)/tickets)
            actual[deal[0],deal[1]] += 1/tickets
    if actual.keys()!=expected.keys() or any(not isclose(actual[k],w) for k,w in expected.items()):
        raise AssertionError("Incorrect conditional pair frequencies")
    return dict(ordered_deals=len(expected), legal_mass=total, proposal_mass=sum(x)*sum(y),
                compatibility=total/(sum(x)*sum(y)), exact_marginals=2)


class Blockers104(TestCase):
    def test_enumerated_pair_distribution(self):
        self.assertGreater(acceptance104()["legal_mass"],0)

    def test_impossible_or_extremely_sparse_and_zero_tail(self):
        combos = (("Ah","As"),("As","Ks"),("Kh","Ks"),("Ah","Kh"))
        with self.assertRaisesRegex(ValueError,"No consistent"):
            _case(combos,[1,0,0,0],[0,1,0,0])
        sampler,audit = _case(combos,[10**7,0,0,0],[0,10**7,1,0])
        self.assertLess(audit[0]["joint104"]["compatible_probability"],1e-6)
        for u in (0.,.5,1.-2**-53):
            self.assertEqual(sampler.draw(u,u),{0:combos[0],1:combos[2]})

    def test_regular_sampling_preserves_seeded_rollouts_and_action_evidence(self):
        for n in (8,400):
            spot = table(3,"flop")
            run = base73.run(spot,refine=False,samples=n)
            with patch.object(blockers104,"condition",return_value=None):
                old = base73.run(spot,refine=False,samples=n)
            self.assertEqual(run["actions"],old["actions"])
            for seat,audit in run["ranges"].items():
                self.assertEqual(audit["route"],old["ranges"][seat]["route"])
                step = audit["route"][0]["range_change"]
                self.assertNotEqual(step["before_mass"],step["after_mass"])
                row = audit["joint104"]
                self.assertEqual(row["sampler"],"whole_proposal")
                self.assertAlmostEqual(sum(row["after_mass"]),1.)
                self.assertAlmostEqual(sum(row["delta"]),0.)
                self.assertGreater(max(map(abs,row["delta"])),0.)

    def test_direct_sampling_used_in_both_rollout_paths(self):
        original = tree.adjusted_weights
        def narrow(*args,**kwargs):
            weights,audit = original(*args,**kwargs)
            weights[next(iter(weights))] = 10**11
            return weights,audit
        with patch.object(tree,"adjusted_weights",narrow):
            for n in (4,400):
                run = base73.run(table(3,"river"),refine=False,samples=n)
                for audit in run["ranges"].values():
                    self.assertEqual(audit["joint104"]["sampler"],"conditional")

    def test_other_live_counts_do_not_claim_pair_posterior(self):
        for n in (2,4):
            run = base73.run(table(n,"flop"),refine=False,samples=4)
            for audit in run["ranges"].values():
                self.assertNotIn("joint104",audit)
