"""Offline extensive-form solver. Finite perfect recall, two players zero sum by default.
For game.n > 2, utility(s) returns a vector. No Nash convergence guarantee then.
Game.root is a state. player(s) returns -2 for a leaf (utility(s) for P0),
-1 for chance (chance(s) yields action, probability pairs), else player ID.
info(s) is a globally unique string per information set, actions(s) gives
ordered action names, and child(s, a) advances one action. Full tree in RAM.
"""
import math
import random
from collections import defaultdict
from functools import cache


def normalize(row):
    total = sum(row)
    return [x / total for x in row] if total else [1 / len(row)] * len(row)


class Solver:
    def __init__(self, game, method='cfr+', seed=42):
        if method not in ('cfr+', 'mccfr'):
            raise ValueError(method)
        self.n = getattr(game, "n", 2)
        self.method = method
        self.rng = random.Random(seed)
        self.iterations = 0
        self.sets = defaultdict(list)
        self.actions = {}
        self.nodes = []
        recall = {}

        def build(s, past):
            p = game.player(s)
            key = None
            probs = ()
            children = ()
            if p == -2:
                u = game.utility(s)
                key = (float(u), -float(u)) if self.n == 2 else tuple(map(float, u))
                if len(key) != self.n or not all(map(math.isfinite, key)):
                    raise ValueError('invalid payoff')
            elif p == -1:
                actions, probs = zip(*game.chance(s))
                if min(probs) < 0 or not math.isclose(sum(probs), 1):
                    raise ValueError('invalid chance distribution')
                children = tuple(build(game.child(s, a), past) for a in actions)
            elif p in range(self.n):
                key = game.info(s)
                actions = tuple(game.actions(s))
                if not actions or len(actions) != len(set(actions)):
                    raise ValueError('invalid actions')
                signature = p, actions, past[p]
                if recall.setdefault(key, signature) != signature:
                    raise ValueError(f'inconsistent information or imperfect recall: {key}')
                self.actions[key] = actions
                children = []
                for a in actions:
                    updated = list(past)
                    updated[p] += ((key, a),)
                    children.append(build(game.child(s, a), updated))
                self.sets[key].append(len(self.nodes))
            else:
                raise ValueError('invalid player')
            self.nodes.append((p, key, children, probs))
            return len(self.nodes) - 1

        self.root = build(game.root, [()] * self.n)
        self.regret = {k: [0.] * len(a) for k, a in self.actions.items()}
        self.avg = {k: [0.] * len(a) for k, a in self.actions.items()}

    def train(self, iterations):
        plus = self.method == 'cfr+'
        nodes = self.nodes
        strategy = {k: normalize([max(0., x) for x in r]) for k, r in self.regret.items()}

        def visit(i, own, other, chance):
            p, k, children, probs = nodes[i]
            if p == -2:
                return k[target]
            if p == -1:
                if not plus:
                    # Sample from true chance, so reach / sampling probability = 1.
                    return visit(self.rng.choices(children, probs)[0], own, other, chance)
                return sum(q * visit(j, own, other, chance*q) for j, q in zip(children, probs))
            row = strategy[k]
            if p != target:
                return sum(q * visit(j, own, other*q, chance) for j, q in zip(children, row))
            values = [visit(j, own*q, other, chance) for j, q in zip(children, row)]
            value = sum(q*v for q, v in zip(row, values))
            r, avg = self.regret[k], self.avg[k]
            touched.add(k)
            # Chance adds the same constant factor per infoset to the mean.
            for a, q in enumerate(row):
                r[a] += chance * other * (values[a] - value)
                avg[a] += weight * own * chance * q
            return value

        for _ in range(iterations):
            self.iterations += 1
            weight = self.iterations if plus else 1
            for target in range(self.n):
                touched = set()
                visit(self.root, 1., 1., 1.)
                # Freeze policy for each traversal. Clip only after aggregation.
                for k in touched:
                    positive = [max(0., r) for r in self.regret[k]]
                    if plus:
                        self.regret[k] = positive
                    strategy[k] = normalize(positive)
        return self

    def policy(self):
        return {k: dict(zip(self.actions[k], normalize(avg))) for k, avg in self.avg.items()}

    def evaluate(self, policy=None):
        """Exact BR against average strategy, respecting hidden information."""
        policy = self.policy() if policy is None else policy
        rows = {}
        for k, actions in self.actions.items():
            row = [policy[k][a] for a in actions]
            if min(row) < 0 or not math.isclose(sum(row), 1):
                raise ValueError(f'invalid strategy at {k}')
            rows[k] = row

        def score(player, target=None):
            # Tree stored postorder. Ignore responding player's reach.
            reach = [0.] * len(self.nodes)
            reach[self.root] = 1.
            for i in reversed(range(len(self.nodes))):
                p, k, children, probs = self.nodes[i]
                for a, j in enumerate(children):
                    reach[j] = reach[i] * (1. if p == target else
                                          probs[a] if p == -1 else rows[k][a])

            @cache
            def choice(k):
                # One action across all histories in the information set.
                return max(range(len(rows[k])), key=lambda a: sum(
                    reach[i] * value(self.nodes[i][2][a]) for i in self.sets[k]))

            @cache
            def value(i):
                p, k, children, probs = self.nodes[i]
                if p == -2:
                    return k[player]
                if p == target:
                    return value(children[choice(k)])
                return sum(q * value(j) for j, q in zip(children, probs if p == -1 else rows[k]))

            return value(self.root)

        if self.n > 2:
            values = [score(i) for i in range(self.n)]
            br = [score(i, i) for i in range(self.n)]
            gains = [max(0., b-v) for b, v in zip(br, values)]
            return dict(values=values, best_response=br, gains=gains, nash_conv=sum(gains))
        v, b0, b1 = score(0), score(0, 0), score(1, 1)
        gap = max(0., b0 + b1)
        return dict(value_p0=v, br_p0=b0, br_p1=b1, nash_conv=gap, exploitability=gap/2)
