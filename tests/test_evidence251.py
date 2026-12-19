from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import evidence251 as proof, hand112, table111, training121
from poker_ai_pro.dynamic167 import _deal
from poker_ai_pro.round162 import Round


def passive(v):
    return ("CALL" if v.due else "CHECK",v.call)


class Evidence251(TestCase):
    def checked(self,record):
        replay = proof.verify(json.loads(json.dumps(record)))
        self.assertEqual(replay["status"],"verified",replay)
        self.assertEqual(replay["actions"],len(record["actions"]))
        return record["settlement"]

    def test_public_prefix_only_and_exact_debits(self):
        deal = table111.deal(19,hand=2,button=6,bb=4)
        def policy(v):
            self.assertFalse(any(hasattr(v,k) for k in ("holes","seed","result","evidence251")))
            return passive(v)
        e = hand112.play(deal,policy,evidence251=True).evidence251
        result = self.checked(e)
        self.assertEqual(len(e["actions"]),36)
        for index,a in enumerate(e["actions"]):
            before,after=a["before"],a["after"]
            expected=deal.view(a["seat"],a["street"])
            self.assertEqual(before["board"],list(expected.board))
            self.assertEqual(before["hand"],list(expected.hand))
            self.assertFalse({"holes","seed","settlement","showdown","history"} & before.keys())
            self.assertEqual(before["public_prefix_length"],index)
            self.assertEqual(after["stack"],before["stack"]-a["paid"])
            self.assertEqual(after["pot"],before["pot"]+a["paid"])
            lo,hi=before["menu"][a["kind"]]
            self.assertTrue(lo<=a["target"]<=hi)
        self.assertEqual(result["chips"],result["combined"])
        self.assertEqual(e["rules"]["rake"]["cap"],12)

    def test_all_in_side_pots_return_and_folded_holes(self):
        e=proof.simulate(22,styles=[lambda v:("ALL_IN",v.ceiling) if v.minimum else passive(v)]*9,
                         stacks={i:i*100 for i in table111.SEATS})
        settled=self.checked(e)
        self.assertEqual(len(settled["pots"]),8)
        self.assertEqual(settled["returns"][0]["amount"],100)
        self.assertEqual(sum(settled["chips"].values()),-18)
        walk=self.checked(proof.simulate(1,styles=[lambda v:("FOLD",0)]*9))
        self.assertEqual((walk["showdown"],walk["board"],walk["rake"]),({},[],0))

    def test_open_and_completed_squid_rounds_distinguished(self):
        for bb in (4,6):
            def run(owners):
                return self.checked(proof.simulate(5,bb=bb,holders=owners,styles=[lambda v:("FOLD",0)]*9))
            pending=run(())
            self.assertEqual(pending["awards"],[8])
            self.assertIsNone(pending["combined"])
            self.assertIsNone(pending["transfers"])
            closed=run(range(1,8))
            self.assertEqual(closed["transfers"]["9"],-48*bb)
            self.assertEqual(sum(closed["combined"].values()),-closed["rake"])

    def test_dynamic_winner_keeps_departed_owner(self):
        slots={i:f"P{i}" for i in range(1,8)}
        state=Round([*slots.values(),"away"],["away"],["away"],bb=6)
        d=_deal(9,slots,1,6)
        result=hand112._play(d,passive,tuple(slots),None,evidence251=True,dynamic251=(9,state,slots))
        settled=self.checked(result.evidence251)
        self.assertIn("away",settled["holders_after"])
        self.assertNotIn("away",settled["chips"])

    def test_missing_evidence_separate_from_forged_fields(self):
        original=proof.simulate(13,hand=2)
        incomplete=deepcopy(original)
        del incomplete["actions"][0]["before"]["menu"]
        self.assertEqual(proof.verify(incomplete)["status"],"incomplete")
        for section,key,value in (("before","effective",0),("before","board",["Ac","As","7h"]),
                                  ("after","stack",0),("settlement","rake",2000)):
            record=deepcopy(original)
            fields=record[section] if section=="settlement" else record["actions"][0][section]
            fields[key]=value
            record.pop("sha256")
            record["sha256"]=proof._digest(record)
            self.assertEqual(proof.verify(record)["status"],"invalid")

    def test_real_engine_checkpoint_has_replayable_trace(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            result=training121.run(29,1,samples=8,ledger=root/"ledger",checkpoint=root/"hands")
            record=result["units"][0]["games"][0]
            self.checked(record["evidence251"])
            self.assertEqual([a["kind"] for a in record["evidence251"]["actions"]],
                             [a["kind"] for a in record["events"]])
