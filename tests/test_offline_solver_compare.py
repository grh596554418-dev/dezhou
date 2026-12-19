import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from poker_ai_pro.g54.strategy.offline_compare import compare, configuration, normal

FIXTURES = Path(__file__).with_name("offline_solver_fixture.json")


class OfflineSolverTest(unittest.TestCase):
    def test_replay_matching(self):
        for street, record in json.loads(FIXTURES.read_bytes()).items():
            with self.subTest(street=street), TemporaryDirectory() as directory:
                root = Path(directory)
                key = normal(configuration(record))
                first = key["legal"][0]
                action = first["action_type"]
                amount = first["min_amount"]
                tree = dict(actions={action: [amount]}, tree={"fixture": True})

                def write(name, value):
                    data = json.dumps(value).encode()
                    (root / name).write_bytes(data)
                    return dict(file=name, sha256=hashlib.sha256(data).hexdigest())

                action_key = f"{action}:{amount}"
                combo = dict(cards=record["input_snapshot"]["state"]["hero_cards"],
                             frequencies={action_key: 1.0})
                if street == "preflop":
                    combo["ev"] = {action_key: 0.0}
                write("tree.json", tree)
                manifest = dict(data_class="SYNTHETIC", unit="chips", value_scope="CHIP_ONLY",
                                source="Test fixture", authorization="Synthetic", solver_name="Fixture",
                                solver_version="1", strategy_version="1",
                                configuration=write("config.json", dict(decision=key, betting_tree=tree)),
                                result=write("result.json", dict(combos=[combo])))
                write("manifest.json", manifest)
                paths = (root / "manifest.json", root / "tree.json")
                result = compare(record, *paths, synthetic=True)
                self.assertEqual(result["status"], "SYNTHETIC_MATCH")
                self.assertEqual(result["hero"]["ev"], combo.get("ev"))
                self.assertIsNone(result["recommendation"])
                self.assertEqual(compare(record, *paths)["status"], "NAMESPACE_MISMATCH")
                manifest["data_class"] = "VERIFIED"
                write("manifest.json", manifest)
                self.assertEqual(compare(record, *paths)["status"], "MANIFEST_NOT_APPROVED")
                manifest["data_class"] = "SYNTHETIC"
                write("manifest.json", manifest)
                write("tree.json", dict(tree, tree={"different": True}))
                self.assertEqual(compare(record, *paths, synthetic=True)["status"], "NO_EXACT_MATCH")
                write("tree.json", tree)
                write("result.json", {})
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    compare(record, *paths, synthetic=True)
