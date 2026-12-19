"""Preview bridge for a user-owned simulator. No capture or player controls."""
from hashlib import sha256
from hmac import compare_digest, digest
import json
from time import time

from poker_ai_pro.g54_offline_tree import evaluate


def canonical(message):
    return json.dumps(message, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class TrainingBridge:
    def __init__(self, source, session, key, *, now=time):
        if not source or not session or len(key) < 32:
            raise ValueError("A paired source, session and 256-bit secret are required")
        self.source, self.session, self.key = source, session, key
        self.now = now
        self.sequence = -1

    def receive(self, message, signature):
        """Return current conditional output, or None to clear the consumer."""
        try:
            expected = digest(self.key, canonical(message), "sha256").hex()
            if not compare_digest(expected, signature):
                return None
            if message["source"] != self.source or message["session"] != self.session:
                return None
            sequence, issued = message["sequence"], message["issued"]
            if type(sequence) is not int or sequence <= self.sequence or type(issued) not in (int, float):
                return None
            if not 0 <= self.now() - issued < 10:
                return None
            self.sequence = sequence
            if message["event"] != "hero_turn":
                return None
            snapshot = message["decision"]["input_snapshot"]
            if snapshot["state"]["hero_to_act"] is not True:
                return None
            if snapshot["replay"]["source_sha256"] != sha256(self.session.encode()).hexdigest():
                return None
            result = evaluate(message["decision"], samples=1200)
            if not 0 <= self.now() - issued < 10:
                return None
            return {"mode": "TRAINING_CONDITIONAL", "expires_at": issued + 10,
                    "sequence": sequence, "decision": result}
        except (KeyError, ValueError, TypeError, AttributeError):
            return None
