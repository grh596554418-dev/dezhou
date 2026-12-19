"""Bind response samples to the requested game and connected source groups."""
from collections import defaultdict
import re

from .response_models import training_allowed


_SESSION = re.compile(r"\d{8}_\d{4}(?:\d\d)?")
_DEPTHS = ("<=40bb", "<=100bb", ">100bb")


def _key(game):
    if not isinstance(game, (list, tuple)) or len(game) != 3:
        return None
    sb, bb, mode = game
    if (type(sb) is int and type(bb) is int and sb > 0 and bb == 2*sb
            and isinstance(mode, str) and mode.strip()):
        return sb, bb, mode.strip().replace("-", "_")
    return None


def _game(row):
    if "game" in row:
        key = _key(row["game"])
        if key is None:
            return False
        if any(field in row and row[field] != value for field, value in zip(("sb","bb","mode"), key)):
            return False
        return key
    if any(k in row for k in ("sb", "bb", "mode")):
        return _key((row.get("sb"), row.get("bb"), row.get("mode"))) or False
    return None


def bind(rows, game):
    """A single decision snapshot. No retained global player or source state."""
    target = _key(game)
    if game is not None and not target:
        raise ValueError("Invalid response history game")
    keys = [_game(r) for r in rows]
    explicit = set(keys) - {None, False}
    # Old callers supply an untagged, already SQL-filtered single-game stream.
    # Never combine it with tagged rows, or pool different tagged games.
    if not target and len(explicit) == 1:
        target = next(iter(explicit))
    legacy = game is None and not explicit and False not in keys
    screened, parents, held = [], {}, set()
    excluded = defaultdict(int)
    members = defaultdict(set)

    def root(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for row, key in zip(rows, keys):
        if not legacy and (not target or key != target):
            excluded["game"] += 1
            continue
        hand = row.get("hand_id")
        if type(hand) is not int or hand < 0:
            continue
        for player in (row.get("player_id"), *(row.get("participants94") or ())):
            if type(player) is int and player > 0:
                members[player].add(hand)
        source = row.get("source_sha256")
        archive = row.get("source_archive_sha256") or source
        if any(not isinstance(s, str) or not s.strip() for s in (source, archive)):
            excluded["source"] += 1
            continue
        source, archive = source.strip().lower(), archive.strip().lower()
        label = str(row.get("source_label") or "")
        session = _SESSION.search(label)
        tokens = [("file", source), ("file", archive), ("hand", hand)]
        if session:
            tokens.append(("session", session[0]))
        for token in tokens:
            parents.setdefault(token, token)
        group = root(tokens[0])
        for token in tokens[1:]:
            parents[root(token)] = group
        if not all(training_allowed(dict(source_sha256=s, source_label=label)) for s in (source, archive)):
            held.add(group)
        screened.append((row, group))
    reserved = {root(s) for s in held}
    eligible = []
    for row, group in screened:
        group = root(group)
        if group in reserved:
            excluded["reserved"] += 1
            continue
        if row.get("inferred94") or row.get("provenance", "imported") != "imported":
            excluded["inferred"] += 1
            continue
        depth = row.get("depth")
        eligible.append(dict(row, _source_group94=group, depth=depth if depth in _DEPTHS else None))
    summary = dict(scope_game=f"{target[0]}/{target[1]} {target[2]}" if target else None,
                   scope_game_excluded=excluded["game"], scope_missing_source=excluded["source"],
                   scope_reserved=excluded["reserved"], scope_inferred=excluded["inferred"],
                   response_basis="observed_actions_only")
    return eligible, members, summary
