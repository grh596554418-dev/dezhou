"""Nine dealt. The seven folds include a small blind whose chips stay in the pot."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import base73
from poker_ai_pro.live_g54 import LiveG54
from poker_ai_pro.state import TableState
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review.ranges import RouteAction
from poker_ai_pro.offline_review.dynamic164 import Dynamic164
from poker_ai_pro.offline_review.training_capture import TrainingAdvice
from poker_ai_pro.offline_review.theory81 import check
from poker_ai_pro.seat_rules import positions_by_seat
from poker_ai_pro.g54.poker_math.settlement import layer_pots
from tests import test_dynamic164
from tests.test_advice184 import model


class HeadsUp217(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"decisions.jsonl"
        self.engine=LiveG54(self.path.with_suffix(".sqlite"),"3/6","classic-squid")
        self.f=test_dynamic164.DynamicEvidence()
        self.f.setUp()
        self.f.d=Dynamic164(6,panel_names=True)
        self.assertEqual(self.f.pair(1,9,(3,)),"verified")

    def decide(self, stack=700, *, missing=False, side=False, opponent_missing=False):
        f=self.f
        f.frame(1,9,(3,))
        seats=set(range(1,10))
        live={1,8,7} if side else {1,8}
        absent=(seats-live if missing else set()) | ({8} if opponent_missing else set())
        for seat in absent:
            f.o.fields[f"seat.{seat}.occupied"]=Field(False,1)
            f.o.fields[f"squid.seat.{seat}"]=Field()
            f.o.fields[f"seat.{seat}.bet"]=Field()
        f.o.fields["seat.8.bet"]=Field(40,1)
        pre=(6,0,0,0,0,0,6 if side else 0,6,3)
        flop=(0,)*7+(40,0)
        base=27+sum(pre)
        f.o.fields["pot.total"]=Field(base+40,1)
        f.o.fields["pot.collected"]=Field(base,1)
        s=TableState(f.index,"ok",hand_id=f.st.hand_id,street="flop",dealer=1,evidence=f.o.frame_id,
                     hero_cards=("Ac","Jc"),visible_cards=("Kh","2c","7h"),pot=base+40,
                     seats=tuple(i not in absent for i in range(1,10)),contributions=flop,
                     stacks=(991,)+(stack,)*5+(0 if side else stack,951,stack),hero_to_act=True,
                     squid_owners=tuple(f.o.fields[f"squid.seat.{i}"].value for i in range(1,10)),
                     squid_remaining=7)
        f.d.observe(s,f.o,f.ids)
        tracker=SimpleNamespace(collected={"preflop":27,"flop":base},dynamic164=f.d,
                                balanced={"preflop":(pre,()),"flop":(flop,())})
        moves=[(i,"call",6) if side and i==7 else (i,"fold",None) for i in range(7,1,-1)]
        moves.extend([(1,"call",6),(9,"fold",None),(8,"check",None),(8,"bet",40)])
        route=[RouteAction("flop" if kind=="bet" else "preflop",i,kind,cost,
                           evidence=f"{n}:{n}:read") for n,(i,kind,cost) in enumerate(moves)]
        result=self.engine.evaluate(s,tracker=tracker,route=route,positions=positions_by_seat(1,seats),
            identities=(),source="f"*64,frame=20,log_path=self.path,scope="test",observation=f.o)
        if not opponent_missing:
            self.assertEqual(result["ledger_status"],"READY",result.get("failure_reason"))
        return result

    def test_flop_single_opponent(self):
        baseline=None
        with closing(TrainingAdvice(evaluate_tree=lambda *a,**kw:model())) as controller:
            for value,missing in [(700,False),(None,False),(1,False),(99999,False),(None,True)]:
                record=self.decide(value,missing=missing)
                snap=record["input_snapshot"]
                r=snap["replay"]
                self.assertEqual(r["participants215"]["contenders"],[1,8])
                self.assertEqual(snap["state"]["pot"],82)
                self.assertEqual(r["participants215"]["round_players"],sorted(self.f.d.ledger.current.players))
                self.assertEqual(len(r["participants215"]["round_players"]),9)
                game=base73.run(record,seed=27,samples=12,refine=False)
                review=check(game,require_baseline=True,snapshot=snap)
                self.assertEqual(review["status"],"verified",review)
                scores=[(x["action"],x["target"],x["chip_ev"],x["total_ev"]) for x in game["actions"]]
                self.assertTrue(scores and all(x[-1] is not None for x in scores))
                controller.update(record)
                current=(scores,record["legal_actions"],controller.job)
                if baseline is None:
                    baseline=current
                self.assertEqual(current,baseline)

    def test_active_seat_unconfirmed_is_not_a_fold(self):
        result=self.decide(None,missing=True,opponent_missing=True)
        snap=result["input_snapshot"]
        self.assertIn(8,snap["replay"]["participants215"]["contenders"])
        self.assertNotEqual(result["ledger_status"],"READY")
        self.assertNotIn("folded217",snap["replay"].get("dynamic164",{}))

    def test_short_all_in_remains_in_main_only(self):
        snap=self.decide(None,missing=True,side=True)["input_snapshot"]
        row=snap["replay"]["participants215"]
        self.assertEqual(row["actors"],[1,8])
        self.assertEqual(row["all_in"],[7])
        self.assertEqual(row["contenders"],[1,7,8])
        paid={s:sum(x.get("amount",0) for x in snap["replay"]["actions"] if x["seat"]==s)
              for s in row["dealt"]}
        paid[8]+=6
        paid[9]+=3
        paid[1]+=40
        layers=layer_pots(dict.fromkeys(paid,3),paid,set(row["contenders"]),merge=True)
        self.assertEqual([(p.gross,p.eligible) for p in layers],[(48,(1,7,8)),(80,(1,8))])
