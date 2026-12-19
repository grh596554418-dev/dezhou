"""Bounded exact conditional sampling over physical, integer-weighted deals."""
from functools import lru_cache

MAX_STATES = 65_536
MAX_TRANSITIONS = 262_144


class JointMassLimit(ValueError):
    """Exact compatibility mass exceeds the safe per-decision budget."""


class JointSampler:
    def __init__(self, rows, blocked, check):
        self.rows = rows
        self.blocked = blocked
        states = transitions = 0

        @lru_cache(maxsize=None)
        def mass(depth, used):
            nonlocal states, transitions
            check()
            states += 1
            if states > MAX_STATES:
                raise JointMassLimit("Joint mass state budget exceeded")
            if depth == len(rows):
                return 1
            result = 0
            for mask, weight in rows[depth]:
                transitions += 1
                if transitions > MAX_TRANSITIONS:
                    raise JointMassLimit("Joint mass transition budget exceeded")
                if transitions % 64 == 0:
                    check()
                if not used & mask:
                    result += weight * mass(depth+1, used | mask)
            return result

        try:
            self.total = mass(0, blocked)
        except BaseException:
            mass.cache_clear()
            raise
        self.mass = mass
        self.states = states
        self.transitions = transitions

    def close(self):
        self.mass.cache_clear()

    def draw(self, rng, check):
        used = self.blocked
        total = self.total
        chosen = []
        for depth, row in enumerate(self.rows):
            check()
            ticket = rng.randrange(total)
            for index, (mask, weight) in enumerate(row):
                if index % 64 == 0:
                    check()
                if used & mask:
                    continue
                suffix = self.mass(depth+1, used | mask)
                weighted = weight * suffix
                if ticket < weighted:
                    chosen.append(index)
                    used |= mask
                    total = suffix
                    break
                ticket -= weighted
            else:
                raise RuntimeError("Inconsistent exact joint probability mass")
        return tuple(chosen), used
