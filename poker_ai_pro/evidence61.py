"""Offline provenance check only. The manifest stores no actions or strategies."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

ASSET = Path(__file__).resolve().parents[1]/'poker_ai_pro_reports/evidence61.json'
EXPECTED = 'f3827fd6849536792429cad099017d48de7ec6402811471a3a44d158b164a134'


@lru_cache(maxsize=1)
def _proofs(raw, digest):
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Replay evidence mismatch')
    return frozenset(x['proof'] for x in json.loads(raw)['rows'] if x['proof'])


def verify_evidence(key, replay):
    """Authenticate the validated state and complete replay provenance together."""
    from .retrieval58 import _hash
    try:
        return _hash([key, replay]) in _proofs(ASSET.read_bytes(), EXPECTED)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
        return False
