"""Kuhn poker with one-chip antes, one-unit bets and six equiprobable deals."""
from itertools import permutations
import json
from pathlib import Path
if __package__:
    from .solver import Solver
else:
    from solver import Solver


class Kuhn:
    root = None
    cards = 'JQK'

    def player(self, s):
        if s is None:
            return -1
        return {'': 0, 'x': 1, 'b': 1, 'xb': 0}.get(s[1], -2)

    def chance(self, s):
        return [(cards, 1/6) for cards in permutations(self.cards, 2)]

    def actions(self, s):
        return ('f', 'c') if s[1].endswith('b') else ('x', 'b')

    def info(self, s):
        p = self.player(s)
        return f'{p}:{s[0][p]}:{s[1]}'

    def child(self, s, a):
        return (a, '') if s is None else (s[0], s[1]+a)

    def utility(self, s):
        (a, b), h = s
        if h.endswith('f'):
            return 1 if h == 'bf' else -1
        sign = 1 if self.cards.index(a) > self.cards.index(b) else -1
        return sign * (1 if h == 'xx' else 2)


def benchmark():
    result = dict(game='Kuhn', seed=42, equilibrium_value_p0=-1/18,
                  actions=dict(x='check', b='bet', f='fold', c='call'))
    for method in ['cfr+', 'mccfr']:
        solver = Solver(Kuhn(), method)
        curve = []
        for t in [0, 10, 100, 1000, 5000, 10000, 25000]:
            solver.train(t-solver.iterations)
            curve.append(dict(iterations=t, **solver.evaluate()))
        result[method] = dict(strategy=solver.policy(), convergence=curve)
    return result


if __name__ == '__main__':
    data = benchmark()
    Path(__file__).with_suffix('.json').write_text(json.dumps(data, indent=2, allow_nan=False), 'utf8')
    for m in ('cfr+', 'mccfr'):
        print(m, data[m]['convergence'][-1])
