"""Finite abstractions only. No claim about the unabstracted poker game."""
from fractions import Fraction
from itertools import combinations, product
from math import isfinite, prod


def _linear(rows):
    """Gauss-Jordan over rationals. Last column is the RHS."""
    for k in range(len(rows)):
        pivot = next((i for i in range(k, len(rows)) if rows[i][k]), None)
        if pivot is None:
            return None
        rows[k], rows[pivot] = rows[pivot], rows[k]
        rows[k] = [x / rows[k][k] for x in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[k]:
                rows[i] = [x - row[k] * y for x, y in zip(row, rows[k])]
    return [row[-1] for row in rows]


def _maximin(matrix):
    """At a vertex with k positive weights, k opponent constraints bind."""
    m, n = len(matrix), len(matrix[0])
    best = None
    for k in range(1, min(m, n) + 1):
        for support in combinations(range(m), k):
            for binding in combinations(range(n), k):
                rows = [[Fraction(1)] * k + [Fraction(0), Fraction(1)]]
                rows.extend([matrix[i][j] for i in support] + [Fraction(-1), Fraction(0)]
                            for j in binding)
                solution = _linear(rows)
                if solution is None or min(solution[:-1]) < 0:
                    continue
                value = solution[-1]
                if best is not None and value <= best[0]:
                    continue
                weights = dict(zip(support, solution[:-1]))
                if all(sum(w * matrix[i][j] for i, w in weights.items()) >= value
                       for j in range(n)):
                    best = value, [weights.get(i, Fraction(0)) for i in range(m)]
    return best


def solve_two(matrix):
    """Solve a small zero-sum game exactly for the supplied decimal payoffs."""
    a = [[Fraction(str(x)) for x in row] for row in matrix]
    if not a or not a[0] or any(len(row) != len(a[0]) for row in a):
        raise ValueError("Need nonempty rectangular matrix")
    v, p = _maximin(a)
    w, q = _maximin([[-x for x in col] for col in zip(*a)])
    if v != -w:
        raise ArithmeticError("Inconsistent primal and dual")
    return dict(method="exact_matrix", values=[float(v), float(w)], exact_value=str(v),
                policies=[list(map(float, x)) for x in (p, q)], gap=0., gaps=[0., 0.],
                joint=[dict(actions=[i, j], probability=float(x*y))
                       for i, x in enumerate(p) if x for j, y in enumerate(q) if y])


def solve_many(payoffs, iterations=500):
    """Full-information regret matching in a simultaneous game.

    The returned joint is the mean of per-round product distributions. Gap
    measures the best unconditional deviation from that joint in chip units.
    Multiplying the returned marginals would destroy correlations.
    """
    if type(iterations) is not int or iterations < 1 or not payoffs:
        raise ValueError("Need payoffs and positive iterations")
    n = len(next(iter(payoffs)))
    if n < 2 or any(len(a) != n or len(u) != n or
                    any(type(x) is not int or x < 0 for x in a) or
                    not all(isfinite(x) for x in u) for a, u in payoffs.items()):
        raise ValueError("Invalid profile or utility")
    sizes = [max(col)+1 for col in zip(*payoffs)]
    if prod(sizes) != len(payoffs):
        raise ValueError("Need the complete zero-indexed action tensor")
    axes = [range(k) for k in sizes]
    mass = dict.fromkeys(product(*axes), 0.)
    regret = [[0.] * k for k in sizes]
    players = range(n)
    for _ in range(iterations):
        policies = []
        for r in regret:
            positive = [max(0., x) for x in r]
            total = sum(positive)
            policies.append([x / total for x in positive] if total else [1/len(r)] * len(r))
        response = [[0.] * k for k in sizes]
        for a in mass:
            probs = [p[x] for p, x in zip(policies, a)]
            prefix = [1.]
            for p in probs:
                prefix.append(prefix[-1]*p)
            mass[a] += prefix[-1]
            suffix = 1.
            for i in reversed(players):
                response[i][a[i]] += prefix[i]*suffix*payoffs[a][i]
                suffix *= probs[i]
        for i in players:
            value = sum(p*x for p, x in zip(policies[i], response[i]))
            for j in axes[i]:
                regret[i][j] += response[i][j] - value

    marginals = [[0.] * k for k in sizes]
    values = [0.] * n
    joint = []
    for a, count in mass.items():
        if count:
            p = count / iterations
            joint.append(dict(actions=list(a), probability=p))
            for i in players:
                marginals[i][a[i]] += p
                values[i] += p * payoffs[a][i]
    gaps = [max(0., max(r)/iterations) for r in regret]
    return dict(method="approximate_cce", iterations=iterations, joint=joint,
                policies=marginals, values=values, gaps=gaps, gap=max(gaps))
