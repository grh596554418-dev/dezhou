"""Replay reviewed legacy evidence only for unchanged inputs in the pinned manifest."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .store import digest

ASSET = Path(__file__).resolve().parents[2]/'poker_ai_pro_reports/approved66.json'
EXPECTED = '198ee9682896c12ed71446f26206a67a97da794e0b8bb8789a9f1ebebbba45f1'
_QUERY_FIELDS = {'as_of', 'cutoff', 'linked_source', 'reviewed_video', 'correction'}


def fingerprint(hand, roster, events):
    source = {k:v for k,v in dict(hand).items() if k not in _QUERY_FIELDS}
    return digest(dict(hand=source,
                       roster=sorted(map(dict, roster), key=lambda r:r['ordinal']),
                       preflop=sorted(map(dict, events), key=lambda e:e['seq'])))


@lru_cache(maxsize=1)
def _approved(raw, expected):
    if sha256(raw).hexdigest() != expected:
        return frozenset()
    entries = json.loads(raw)
    if not isinstance(entries, list) or any(not isinstance(x, str) or len(x)!=64 for x in entries):
        return frozenset()
    return frozenset(entries)


def lookup(hand, roster, events):
    """Return a derived roster, preflop ledger and input digest, or no projection."""
    try:
        key = fingerprint(hand, roster, events)
        if key not in _approved(ASSET.read_bytes(), EXPECTED):
            return None
        from .recovery66 import recover
        players, ledger, _ = recover(hand, roster, events)
        return players, ledger, key
    except (ValueError, TypeError, KeyError, IndexError, OSError, ArithmeticError):
        return None
