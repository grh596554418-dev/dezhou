"""All-in opportunities, with separate models for synthetic and reviewed games."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import exp
from types import SimpleNamespace


def synthetic(replay, dynamic, history_db, profile_snapshot):
    """dynamic must already have passed dynamic_ev165.resolve and input binding."""
    return (dynamic is not None and not dynamic.desktop
            and history_db is None and profile_snapshot is None
            and replay.get("data_class") == "DEMO" and replay.get("table_id") == "offline121"
            and replay.get("legal_rule_profile", {}).get("source") == "synthetic"
            and replay.get("dynamic164", {}).get("detail") == "offline167"
            and not replay.get("reviewed_player_ids"))


@lru_cache(maxsize=16384)
def bot_probability(hand, board, stack, bb, position, due, pot, raises, missing):
    """Marginalize the ten equally likely bot styles. No actual style, RNG or future cards.

    Only for facing a jam without a legal raise. The modeled hand is drawn
    by the engine from public information, never obtained from the deal.
    """
    from .bots113 import STYLES, _score, TIGHT
    score = _score(SimpleNamespace(hand=hand, board=board, stack=stack, bb=bb))
    if score >= .92:
        return 1.
    threshold = (.335 if board else .46 + TIGHT.get(position, 0.))
    threshold += .045 * min(raises, 4) + .42 * due / (pot + due)
    pursuit = 1.5 / missing if missing else 0.
    return sum(1 / (1 + exp((threshold + c["tightness"] - pursuit*c["pursuit"] - score)/.061))
               for c in STYLES.values()) / len(STYLES)


def band(due, pot, before, bb, prior_call):
    # Exclude non-jams, different price ranges and tiny calls facing a huge bet.
    cost = due / (pot + due)
    return (due >= 40*bb and due >= 2*before,
            "short" if due <= 15*bb else "medium" if due < 40*bb else "large",
            "low" if cost <= .25 else "mid" if cost <= .375 else "high", prior_call)


def indexes(rows, game):
    """Use the same SQL cutoff, linked-source exclusions and 12-hand gate as V77.

    The scanner does not certify postflop jams. Ordinary large raises must
    not be substituted for observed decisions against an all-in.
    """
    from .history.calibration77 import prepare
    keys = [band(r["faced"], r["pot_at_call171"], r["pot_before"], game[1], r["prior_call"])
            if r.get("certified171") is True else None for r in rows]
    # Keep excluded contexts visible to source-linking, deduplication and
    # shared-hand rejection while excluding them from response frequencies.
    return {k: prepare([r if key == k else dict(r, action="out_of_band")
                        for key, r in zip(keys, rows)], "preflop", game=game)
            for k in set(keys) - {None}}


class Summary:
    """Count first legal responses to a proactive hero shove by rollout.

    Per-seat conditional frequencies have different denominators. The hand
    estimate comes from joint paths, not their sum or an independence model.
    """
    def __init__(self, bot, existing=()):
        self.existing = sorted(existing)
        self.bot = bot
        self.seats = defaultdict(Counter)
        self.paths = Counter()

    def observe(self, actions):
        hero, _, target = actions[0]
        seen = set()
        continued = 0
        for seat, kind, amount in actions[1:]:
            if seat == hero or seat in seen or kind == "CHECK":
                continue
            seen.add(seat)
            row = self.seats[seat]
            row["opportunities"] += 1
            row["continue_count"] += int(kind != "FOLD")
            row["raise_count"] += int(amount > target)
            continued += int(kind != "FOLD")
            if amount > target:
                break  # following seats face the side-pot raise
        if seen:
            self.paths[continued] += 1

    def report(self):
        n = self.paths.total()
        return dict(model="offline167_style_marginal" if self.bot else "conditional_prior_or_reviewed",
                    unit="simulated_direct_responses", paths=n, counts={str(k): v for k,v in self.paths.items()},
                    already_all_in=self.existing,
                    any_continue=(1-self.paths[0]/n if n else None),
                    seats={str(s): dict(row, probability=row["continue_count"]/row["opportunities"])
                           for s, row in self.seats.items()})
