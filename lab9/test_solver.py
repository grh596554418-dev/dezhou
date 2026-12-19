import unittest
if __package__:
    from .kuhn import Kuhn, Solver, benchmark
else:
    from kuhn import Kuhn, Solver, benchmark


class SolverTests(unittest.TestCase):
    def test_uniform(self):
        s = Solver(Kuhn())
        self.assertEqual(len(s.policy()), 12)
        result = s.evaluate()
        self.assertAlmostEqual(result['value_p0'], 1/8)
        self.assertAlmostEqual(result['br_p0'], 1/2)
        self.assertAlmostEqual(result['br_p1'], 5/12)

    def test_analytic_equilibrium(self):
        solver = Solver(Kuhn())
        equilibrium = {}
        for key, actions in solver.actions.items():
            _, card, history = key.split(':')
            p = {'': [1/3, 0, 1], 'x': [1/3, 0, 1],
                 'b': [0, 1/3, 1], 'xb': [0, 2/3, 1]}[history]['JQK'.index(card)]
            equilibrium[key] = dict(zip(actions, [1-p, p]))
        result = solver.evaluate(equilibrium)
        self.assertAlmostEqual(result['value_p0'], -1/18)
        self.assertAlmostEqual(result['exploitability'], 0)

    def test_convergence(self):
        data = benchmark()
        for method, tolerance in [('cfr+', 0.0001), ('mccfr', 0.01)]:
            curve = data[method]['convergence']
            last = curve[-1]
            self.assertLess(last['exploitability'], tolerance)
            self.assertLess(abs(last['value_p0'] + 1/18), tolerance)
            self.assertLess(last['exploitability'], curve[2]['exploitability'])

    def test_resume(self):
        for method in ['cfr+', 'mccfr']:
            split = Solver(Kuhn(), method).train(15).train(35)
            self.assertEqual(split.policy(), Solver(Kuhn(), method).train(50).policy())

    def test_three_players(self):
        class Three:
            n = 3
            root = ''
            def player(self, s): return len(s) if len(s) < 3 else -2
            def actions(self, s): return ('0', '1')
            def info(self, s): return str(len(s))
            def child(self, s, a): return s + a
            def utility(self, s): return tuple(map(int, s))

        solver = Solver(Three())
        self.assertEqual(solver.evaluate()['gains'], [.5] * 3)
        self.assertLess(solver.train(50).evaluate()['nash_conv'], .002)


if __name__ == '__main__':
    unittest.main()
