import json
import unittest
from itertools import product
from poker_ai_pro.pf_solver import solve_two, solve_many


class TestFiniteGames(unittest.TestCase):
    def test_rectangular_mixed(self):
        r = solve_two([[3, 0, 7], [0, 2, 8]])
        self.assertEqual(r["exact_value"], "6/5")
        self.assertEqual(r["policies"], [[.4,.6],[.4,.6,0.]])
        self.assertEqual(r["values"], [1.2,-1.2])
        self.assertEqual(r["gap"], 0.)
        json.dumps(r, allow_nan=False)

    def test_degenerate_and_negative(self):
        for a, expected in [([[1,1], [1,1]], 1.), ([[-3,-4]], -4.),
                            ([[-3],[-4]], -3.), ([[0,1,-1],[-1,0,1],[1,-1,0]], 0.)]:
            r = solve_two(a)
            self.assertEqual(r["values"][0], expected)
            self.assertAlmostEqual(sum(x["probability"] for x in r["joint"]), 1.)

    def test_joint_and_deviations(self):
        game = {(a,b,c): (4*a*b-c, 2*c-b*a, c-2*a)
                for a,b,c in product(range(2), range(3), range(2))}
        result = solve_many(game)
        json.dumps(result, allow_nan=False)
        joint = {tuple(x["actions"]): x["probability"] for x in result["joint"]}
        self.assertAlmostEqual(sum(joint.values()), 1.)
        for i, policy in enumerate(result["policies"]):
            self.assertAlmostEqual(sum(policy), 1.)
            value = sum(p*game[a][i] for a,p in joint.items())
            self.assertAlmostEqual(value, result["values"][i])
            best = max(sum(p*game[a[:i]+(j,)+a[i+1:]][i] for a,p in joint.items())
                       for j in range(len(policy)))
            self.assertAlmostEqual(max(0, best-value), result["gaps"][i])
        self.assertLess(result["gap"], .05)

    def test_dominant(self):
        game = {a: a for a in product(range(2), repeat=4)}
        r = solve_many(game, 100)
        self.assertAlmostEqual(r["gap"], .005)
        self.assertAlmostEqual(r["values"][0], .995)

    def test_bad_inputs(self):
        for a in ([], [[]], [[1,2],[1]], [[float("nan")]]):
            with self.assertRaises(ValueError):
                solve_two(a)
        for game in ({}, {(1,1):(0,1)}, {(0,0):(1,)}, {(0,0):(float("inf"),1)}):
            with self.assertRaises(ValueError):
                solve_many(game)
