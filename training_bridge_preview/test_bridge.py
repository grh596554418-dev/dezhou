from hashlib import sha256
from hmac import digest
import json
from pathlib import Path
import unittest

from training_bridge_preview.bridge import TrainingBridge, canonical


class BridgeTest(unittest.TestCase):
    def test_only_paired_current_turn_gets_conditional_ev(self):
        case = json.loads(Path("tests/offline_solver_fixture.json").read_bytes())["river"]
        case["input_snapshot"]["replay"]["game"] = "standard"
        case["input_snapshot"]["state"]["hero_to_act"] = True
        case["input_snapshot"]["replay"]["source_sha256"] = sha256(b"session").hexdigest()
        key = bytes(range(32))
        bridge = TrainingBridge("local-test", "session", key, now=lambda: 100)
        msg = dict(source="local-test", session="session", sequence=1,
                   issued=99, event="hero_turn", decision=case)
        sign = lambda body: digest(key, canonical(body), "sha256").hex()
        self.assertIsNone(bridge.receive(msg, "unknown"))
        self.assertIsNone(bridge.receive(dict(msg, source="browser"), sign(dict(msg, source="browser"))))
        result = bridge.receive(msg, sign(msg))
        self.assertEqual(result["mode"], "TRAINING_CONDITIONAL")
        self.assertTrue(result["decision"]["actions"])
        self.assertIsNone(result["decision"]["recommendation"])
        self.assertIsNone(bridge.receive(msg, sign(msg)))
        end = dict(msg, sequence=2,event="left_table")
        self.assertIsNone(bridge.receive(end,sign(end)))
        stale = dict(msg,sequence=3,issued=80)
        self.assertIsNone(bridge.receive(stale,sign(stale)))
