"""Conditional opponent response layers for the training baseline.

One hand contributes at most one unit, shared across its matched decisions.
The empirical layer is a small heuristic shift, not a fitted probability of
bluffing. Individual tendencies must improve held-out action prediction.
"""
from collections import Counter
from math import isfinite

from .raise_responses import counts
from .scope94 import bind


LEVELS = ("same_size", "same_count", "same_prior_call", "same_position", "exact_depth")
ACTIONS = ("fold", "call", "raise")
MIN_HANDS = 12


def mixes(rows, *, street, **context):
    if street != "preflop":
        from .postmix67 import mixes as postflop
        return postflop(rows, street=street, calibrated=True, **context)
    return fit(rows, street=street, **context)


def _events(rows, street):
    # Reject the entire event on conflicting copies, even when one copy has
    # an otherwise ineligible action or size. Unknown players cannot safely
    # be separated from the target.
    unique = {}
    for r in rows:
        if r.get("street", "preflop") != street:
            continue
        key = r.get("hand_id"), r.get("seq")
        if any(type(x) is not int or x < 0 for x in key):
            continue
        if key in unique and unique[key] != r:
            unique[key] = None
        else:
            unique[key] = r
    for r in unique.values():
        if (r and r.get("raise_number") in ("first", "reraise")
                and r.get("size") in ("<=half", "<=pot", ">pot")
                and r.get("action") in ACTIONS and type(r.get("player_id")) is int and r["player_id"] > 0
                and type(r.get("active")) is int and 2 <= r["active"] <= 9
                and type(r.get("prior_call")) is bool):
            yield r


def _bucket(r):
    return r["raise_number"], r["active"] == 2, r["size"]


class _Index:
    """Nested matches, preserving scan order even when depth is unknown."""
    def __init__(self, rows):
        self.hands = len(_hands(rows))
        self.levels = {}
        if self.hands < MIN_HANDS:
            return
        self.levels[()] = rows
        for row in rows:
            key = ()
            for field in ("active", "prior_call", "position", "depth"):
                value = row.get(field)
                if value is None:
                    break
                key += (value,)
                self.levels.setdefault(key, []).append(row)
        self.levels = {k:v for k,v in self.levels.items() if len(_hands(v)) >= MIN_HANDS}

    def select(self, active, prior, position, depth):
        key = (active, prior, position, depth)
        for n in range(4, -1, -1):
            prefix = key[:n]
            if prefix in self.levels:
                return self.levels[prefix], LEVELS[n]
        return None, None


class _Prepared:
    """A private index for exactly one scanned decision. No global cache."""
    def __init__(self, rows, street, game=None):
        self.street = street
        self.length = len(rows)
        self.buckets = {}
        eligible, self.members, self.scope = bind(rows, game)
        for r in _events(eligible, street):
            self.buckets.setdefault(_bucket(r), []).append(r)
        self.splits = {}
        self.results = {}

    def __len__(self):
        # Preserve the distinction between an empty scan and a nonempty
        # scan with no usable opportunities for this particular response.
        return self.length

    def lookup(self, street, kind, active, position, prior, size, depth, player):
        if self.street != street:
            raise ValueError("Response history belongs to a different street")
        bucket = kind, active == 2, size
        key = bucket, player
        if key not in self.splits:
            matched = self.buckets.get(bucket, ())
            own, peers = _split(matched, player, self.members.get(player, set()))
            self.splits[key] = (_Index(own), _Index(peers), len(matched)-len(own)-len(peers))
        own, peers, excluded = self.splits[key]
        group, g_level = peers.select(active, prior, position, depth)
        personal, p_level = own.select(active, prior, position, depth)
        # Several simulation contexts can fall back to exactly the same
        # matched rows. Validate and aggregate that row set just once.
        match = key, id(group), id(personal)
        if match not in self.results:
            self.results[match] = _summarize(group, g_level, personal, p_level,
                player is not None, peers.hands, own.hands, excluded)
        g, p, evidence = self.results[match]
        # Tree logging mutates the returned audit, never the cached record.
        audit = _audit_context(evidence, street, kind, position, active, prior, size, depth)
        audit.update(self.scope)
        return g, p, audit


def prepare(rows, street, *, game=None):
    """Index only the caller's already cutoff- and source-filtered snapshot."""
    return _Prepared(rows, street, game)


def _audit_context(evidence, street, kind, position, active, prior, size, depth):
    audit = dict(model="calibration77", street=street, kind=kind, position=position,
                 active=active, prior_call=prior, size=size, depth=depth)
    audit.update({k: v.copy() if isinstance(v, dict) else v for k, v in evidence.items()})
    return audit


def _hands(rows):
    return {r["hand_id"] for r in rows}


def _frequencies(rows):
    """Average the within-hand frequency vectors, not the raw event counts."""
    totals = Counter(r["hand_id"] for r in rows)
    rate = Counter()
    for r in rows:
        rate[r["action"]] += 1 / totals[r["hand_id"]]
    return tuple(rate[k] / len(totals) for k in ACTIONS)


def _weight(rows, level):
    # 24 neutral prior hands. Each matched condition restores one fifth of
    # the maximum influence. Unknown stack depth and a single source reduce
    # confidence independently. This is a heuristic cap, not a confidence CI.
    n = len(_hands(rows))
    specificity = (1 + LEVELS.index(level)) / len(LEVELS)
    unknown = {r["hand_id"] for r in rows if r.get("depth") is None}
    depth = 1 - .5 * len(unknown)/n
    sources = {r["_source_group94"] for r in rows}
    return .25 * n/(n + 24) * specificity * depth * (1. if len(sources) > 1 else .5)


def _validate(personal, peers, level):
    """Train strictly before the latest third of hands, excluding every linked holdout source."""
    dates = {}
    for r in personal + peers:
        at = r.get("as_of_julian")
        if type(at) not in (int, float) or not isfinite(at):
            return dict(status="time_unknown")
        if dates.setdefault(r["hand_id"], at) != at:
            return dict(status="time_conflict")
    times = sorted(dates[h] for h in _hands(personal))
    cutoff = times[-max(4, len(times)//3)]
    held = [r for r in personal if r["as_of_julian"] >= cutoff]
    sources = {r["_source_group94"] for r in held}
    def prefix(rows):
        earlier = [r for r in rows if r["as_of_julian"] < cutoff]
        clean = [r for r in earlier if r["_source_group94"] not in sources]
        return clean, len(_hands(earlier))-len(_hands(clean))

    train, removed = prefix(personal)
    past, peer_removed = prefix(peers)
    report = dict(cutoff=cutoff, training_hands=len(_hands(train)), peer_hands=len(_hands(past)),
                  holdout_hands=len(_hands(held)), shared_source=False, split="earlier_disjoint_sources",
                  training_sources=len({r["_source_group94"] for r in train}),
                  holdout_sources=len(sources), peer_sources=len({r["_source_group94"] for r in past}),
                  excluded_training_hands=removed, excluded_peer_hands=peer_removed)
    if report["training_hands"] < 8 or report["peer_hands"] < MIN_HANDS:
        return dict(report, status="source_overlap" if removed or peer_removed else "insufficient_prefix")
    group, observed = _frequencies(past), _frequencies(train)
    w = _weight(train, level)
    proposed = [(1-w)*a + w*b for a, b in zip(group, observed)]
    truth = _frequencies(held)

    def brier(prediction):
        return 1 + sum(p*p-2*p*y for p, y in zip(prediction, truth))

    before, after = brier(group), brier(proposed)
    return dict(report, status="validated" if after + 1e-8 < before else "no_holdout_gain",
                peer_brier=before, personal_brier=after)


def _layer(rows, level, name, audit):
    weight = _weight(rows, level) if rows else 0.
    sources = {r["_source_group94"] for r in rows}
    rates = _frequencies(rows) if rows else (0., 0., 0.)
    audit[name] = counts(rows)
    audit["chosen_"+name] = level
    audit[name+"_hands"] = len(_hands(rows))
    audit[name+"_players"] = len({r["player_id"] for r in rows})
    audit[name+"_sources"] = len(sources)
    audit[name+"_unknown_depth"] = sum(r.get("depth") is None for r in rows)
    audit[name+"_rate"] = dict(zip(("fold", "call", "reraise"), rates))
    audit[name+"_weight"] = weight
    return (weight, *(weight*p for p in rates))


def fit(rows, *, street, kind, active, position, prior, size, depth, player):
    if (kind not in ("first", "reraise") or size not in ("<=half", "<=pot", ">pot")
            or type(active) is not int or not 2 <= active <= 9):
        raise ValueError("Invalid response context")
    confirmed = type(player) is int and player > 0
    if not confirmed:
        player = None
    if not isinstance(rows, _Prepared):
        rows = prepare(rows, street)
    return rows.lookup(street, kind, active, position, prior, size, depth, player)


def _split(matched, player, shared):
    own = [r for r in matched if r["player_id"] == player]
    # The target can be in a different price band, on another street, or the
    # original bettor. Exclude the hand even if no personal update is eligible.
    peers = [r for r in matched if r["hand_id"] not in shared]
    return own, peers


def _summarize(group, g_level, personal, p_level, confirmed, peer_count, own_count, excluded):
    if not confirmed:
        check = dict(status="identity_unconfirmed")
    elif not personal:
        check = dict(status="insufficient_hands")
    elif not group:
        check = dict(status="no_independent_peers")
    else:
        check = _validate(personal, group, p_level)
    if check["status"] != "validated":
        personal, p_level = [], None
    audit = dict(identity_confirmed=confirmed,
                 group_available_hands=peer_count, personal_available_hands=own_count,
                 excluded_shared_events=excluded,
                 group_reason="matched" if group else "insufficient_hands",
                 personal_reason=check["status"], personal_validation=check,
                 bluff_rate=None, bluff_reason="action_only")
    g = _layer(group or [], g_level, "group", audit)
    p = _layer(personal, p_level, "personal", audit)
    audit.update(net_group_weight=g[0]*(1-p[0]), prior_weight=(1-g[0])*(1-p[0]))
    return g, p, audit
