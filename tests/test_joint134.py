"""Small real solver branches exercise protocol only, never promotion evidence."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro import batch115,engine121,joint134 as joint,profiles132
from tests.test_profiles132 import rows


class Joint134(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.ledger=self.base/"ledger"

    def test_real_solver_identical_cards_and_disjoint_frozen_holdout(self):
        with patch.object(engine121,"policy",wraps=engine121.policy) as policy:
            training=joint.search(121,1,focus="jam_odds",ledger=self.ledger,samples=8)
        self.assertTrue(any(len(call.kwargs["experiment"])>=2 for call in policy.call_args_list))
        self.assertEqual(training["actual_hands"],9)
        for i in range(0,9,3):
            block=training["units"][i:i+3]
            self.assertEqual(len({r["games"][0]["deal"] for r in block}),1)
            self.assertEqual(len({r["games"][0]["decisions"][0]["seed"] for r in block}),1)
        with self.assertRaises(ValueError):
            joint.evaluate(training,123,1,ledger=self.ledger)
        validation=joint.evaluate(training,124,1,ledger=self.ledger,checkpoint=self.base/"test")
        self.assertFalse(validation["accepted"])
        self.assertIn("fixed_precision",validation["reasons"])
        self.assertIn("insufficient_training",validation["reasons"])
        self.assertEqual(validation["candidate"],training["candidate"])
        self.assertFalse({s for line in training["pools"] for s in line}
                         & {s for line in validation["pools"] for s in line})
        with self.assertRaises(ValueError):
            joint.evaluate(training,200,1,ledger=self.ledger)
        altered=deepcopy(training)
        altered["units"][0]["games"][0]["deal"]="not the recorded deal"
        altered.pop("digest")
        altered["digest"]=batch115._digest(altered)
        with self.assertRaises(ValueError):
            joint.evaluate(altered,300,1,ledger=self.ledger)
        with patch.object(joint.core,"_rules",return_value="changed"):
            with self.assertRaises(ValueError):
                joint.evaluate(training,301,1,ledger=self.ledger)

    def test_squid_history_stress_resume_before_completion(self):
        with patch.object(profiles132,"_snapshot",return_value=(rows(),{})):
            pool=profiles132.pool(Path("unused"),squid=True)
        params=dict(seed=1000,hands=1,ledger=self.ledger,checkpoint=self.base/"train",
                    squid=True,samples=3,max_hands=2,focus="squid_odds",pool=pool)
        with self.assertRaises(TimeoutError):
            joint.search(**params,should_stop=lambda:True)
        self.assertTrue((self.base/"train"/"0-baseline-0.json").is_file())
        with patch.object(joint,"_game",wraps=joint._game) as played:
            result=joint.search(**params)
        self.assertEqual(played.call_count,17)
        self.assertEqual(result["incomplete"],9)
        self.assertFalse(result["training_complete"])
        self.assertEqual(result["candidate"],"baseline")
        self.assertEqual(result["opponents"],"historical_stress_simulation")
        with patch.object(joint,"_game",side_effect=AssertionError("replayed")):
            self.assertEqual(joint.search(**params),result)
        with self.assertRaises(ValueError):
            joint.search(**dict(params,squid=False,focus="river"))

    def test_boundaries_and_familywise_gate(self):
        rows=[dict(mean_bb=1.,se=.1,complete=90,incomplete=0) for _ in range(3)]
        training=dict(trials=[dict(recipe="lower",worst_bb=.01)],candidate="lower",
                      training_complete=True,samples=None,hands=90)
        self.assertTrue(joint._gates(training,rows)["accepted"])
        rows[-1].update(mean_bb=.10)
        check=joint._gates(training,rows)
        self.assertFalse(check["accepted"])
        self.assertIn("familywise_floor",check["reasons"])
        self.assertGreater(check["ci95"][0],0.)
        for name in ("jam_odds","range_power","river","postflop","preflop","squid_odds"):
            presets=joint.candidates(True,name)
            self.assertEqual(presets["baseline"],{})
            self.assertNotEqual(presets["lower"][name],presets["upper"][name])
        with self.assertRaises(ValueError):
            joint.candidates(False,"squid_odds")
