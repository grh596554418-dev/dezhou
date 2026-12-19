"""Versioned preflop strategy lookup for externally supplied solutions."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from types import MappingProxyType

from ..poker_math.cards import validate_cards


KINDS = {"fold", "call", "check", "bet", "raise", "all-in"}
POSITIONS = {"UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO", "BTN", "SB", "BB"}
RANKS = "AKQJT98765432"


def hand_class(cards):
    first, second = sorted(validate_cards(cards), key=lambda card: RANKS.index(card[0]))
    ranks = first[0] + second[0]
    if first[0] == second[0]:
        return ranks
    return ranks + ("s" if first[1] == second[1] else "o")


@dataclass(frozen=True)
class Node:
    game: str
    table: str
    seats: int
    position: str
    effective_chips: int
    route: tuple[str, ...]
    decision: str

    def __post_init__(self):
        if (
            self.game != "holdem" or self.table != "cash-3-6-ante3"
            or type(self.seats) is not int or not 2 <= self.seats <= 9
            or self.position not in POSITIONS
            or type(self.effective_chips) is not int or self.effective_chips <= 0
            or not isinstance(self.route, tuple)
            or any(not isinstance(step, str) or not step.strip() for step in self.route)
            or not isinstance(self.decision, str) or not self.decision.strip()
        ):
            raise ValueError("Invalid preflop strategy node")


@dataclass(frozen=True)
class ActionFrequency:
    action: str
    amount: int | None
    weight_ppm: int

    def __post_init__(self):
        sized = self.action in {"bet", "raise", "all-in"}
        if (
            self.action not in KINDS
            or (sized and (type(self.amount) is not int or self.amount <= 0))
            or (not sized and self.amount is not None)
            or type(self.weight_ppm) is not int or not 0 < self.weight_ppm <= 1_000_000
        ):
            raise ValueError("Invalid action frequency")


@dataclass(frozen=True)
class Strategy:
    version: str
    source: str
    rules: str
    sha256: str
    entries: MappingProxyType


class StrategyLibrary:
    def __init__(self):
        self._versions = {}

    def import_file(self, path):
        return self.import_bytes(Path(path).read_bytes())

    def import_bytes(self, raw):
        payload = json.loads(raw)
        version, source, rules = (payload[key] for key in ("version", "source", "rules"))
        if any(not isinstance(value, str) or not value.strip() for value in (version, source, rules)):
            raise ValueError("Version, source and solver rules are required")
        if type(payload["format"]) is not int or payload["format"] != 1:
            raise ValueError("Unsupported strategy format")
        digest = sha256(raw).hexdigest()
        if version in self._versions:
            existing = self._versions[version]
            if existing.sha256 != digest:
                raise ValueError("Version already refers to different data")
            return existing

        entries = {}
        for row in payload["entries"]:
            fields = dict(row["node"])
            if not isinstance(fields["route"], list):
                raise ValueError("Route must be an array")
            fields["route"] = tuple(fields["route"])
            combo = row["hand"]
            if not re.fullmatch(r"[AKQJT98765432]{2}[so]?", combo):
                raise ValueError("Invalid hand class")
            first, second = combo[:2]
            if (first == second and len(combo) != 2) or (
                first != second and (len(combo) != 3 or RANKS.index(first) > RANKS.index(second))
            ):
                raise ValueError("Noncanonical hand class")
            key = (Node(**fields), combo)
            actions = tuple(ActionFrequency(**action) for action in row["actions"])
            if key in entries or len({(a.action, a.amount) for a in actions}) != len(actions):
                raise ValueError("Duplicate node/hand or action/size")
            if sum(action.weight_ppm for action in actions) != 1_000_000:
                raise ValueError("Action weights must sum to 1,000,000")
            entries[key] = actions
        if not entries:
            raise ValueError("Empty strategy package")
        strategy = Strategy(version, source, rules, digest, MappingProxyType(entries))
        self._versions[version] = strategy
        return strategy

    def lookup(self, version, node, cards):
        """Return exact frequencies, or None for an uncovered hand, node or version."""
        combo = hand_class(cards)
        strategy = self._versions.get(version)
        return None if strategy is None else strategy.entries.get((node, combo))
