"""Verify the desktop, exact enumeration and sampled decision paths with dynamic participants."""
from copy import deepcopy
from time import monotonic
from unittest import TestCase
import json

from coverage73 import small
from poker_ai_pro.offline_review.training_capture import TrainingAdvice, _round_key
from poker_ai_pro.base73 import run
from poker_ai_pro.dynamic_ev165 import attach
from poker_ai_pro.round162 import Round
from poker_ai_pro.verify81 import verify
from poker_ai_pro.offline_review.squid_ui79 import build
from tests.spots55 import table
from tests.test_squid79 import closed
from types import SimpleNamespace
def bind(record,held=(),departed=(),away_no=()):
 x=record['input_snapshot'];s,p=x['state'],x['replay']
 seats={str(i):'p'+str(i) for i in p['legal_rule_profile']['clockwise_dealt_seats']}
 r=Round([*seats.values(),*departed,*away_no], [*(seats[str(i)] for i in held),*departed], [*departed,*away_no], p['blinds'][1])
 s.update(squid_remaining=r.remaining,squid_owners=['present' if i in held else 'absent' if str(i) in seats else None for i in range(1,10)],evidence='test:1')
 p['game']='classic-squid'
 packet=dict(status='verified',round=r.as_dict(),seats=seats,frame_id=s['evidence'],hand_id=s['hand_id'],capture_ns=300000000,revision=s['revision'],detail='')
 attach(SimpleNamespace(**s),p,packet)
 return record

from poker_ai_pro.live_g54 import LiveG54
from poker_ai_pro.observation import Observation, Field
from poker_ai_pro.state import TableState
from tempfile import TemporaryDirectory
from pathlib import Path

def live(r, seats, *, recovered=False, stale=False):
    bets = (0, 0, 0, 0, 0, 0, 0, 6, 3)
    badges = (None if recovered else "absent",)+(None,)*6+("absent","absent")
    state = TableState(1, "ok", evidence="desktop:0", hand_id="hand-A", street="preflop", dealer=1,
                       hero_cards=("As", "Ks"), visible_cards=(), pot=18, squid_remaining=r.remaining,
                       seats=(True, False, False, False, False, False, False, True, True),
                       contributions=bets, stacks=(997, None, None, None, None, None, None, 991, 994),
                       hero_to_act=True, squid_owners=badges)
    fields = {"surface":Field("table",.99), "squid.remaining":Field(r.remaining,.96,reason="counter_template"),
              "squid.seat.1":Field(None,0,reason="bottom_badge_covered_by_controls") if recovered else
                             Field("absent",.92,reason="clear_badge_area")}
    obs = Observation(state.evidence,"desktop",100,"H5",fields)
    def read(state, dealt, observation):
        assert dealt == (1,8,9)
        return dict(status="verified",round=r.as_dict(),seats=seats,frame_id=state.evidence,
                    hand_id=state.hand_id,capture_ns=99 if stale else 100,revision=state.revision,
                    hero_recovered=recovered)
    tracker = SimpleNamespace(balanced={"preflop":(bets,())},collected={"preflop":9},dynamic164=read)
    with TemporaryDirectory() as folder:
        runner = LiveG54(Path(folder)/"unused.sqlite", "3/6", "classic-squid")
        return runner.evaluate(state, observation=obs, tracker=tracker, route=(), positions={1:"BTN",8:"BB",9:"SB"},
                               source="a"*64, frame=0, log_path=Path(folder)/"log.jsonl", scope="recording",
                               identities=())


class DynamicEV(TestCase):
    def verified(self, record, *, exact=False):
        q = run(record) if exact else run(record, refine=False, samples=16)
        q = json.loads(json.dumps(q))
        check = verify(q, snapshot=record["input_snapshot"])
        self.assertEqual(check["status"], "verified", check)
        self.assertTrue(build(q,q["actions"][0],record["input_snapshot"])["valid"])
        for row in q["actions"]:
            self.assertAlmostEqual(row["total_ev"], row["chip_ev"]+row["squid_ev"])
        return q

    def test_real_live_gateway_and_adaptive_worker(self):
        seats = {"1":"hero","8":"bb","9":"sb"}
        record = live(Round(seats.values()), seats, recovered=True)
        self.assertEqual(record["ledger_status"],"READY")
        self.assertIsNone(record["selected_action"])
        advice = TrainingAdvice()
        self.addCleanup(advice.close)
        out = advice.timed_calculate(record,None,None,None,monotonic())
        self.assertTrue(out["squid_view79"]["valid"])
        self.assertEqual(out["baseline"]["verify81"]["status"], "verified")
        self.assertEqual(out["baseline"]["squid79"]["payer_cost"],72)
        rejected=live(Round(seats.values()), seats, stale=True)
        self.assertEqual(run(rejected,refine=False,samples=4)["baseline"]["level"], "blocked")

    def test_all_streets_and_both_blinds(self):
        for count,stage in enumerate(("preflop","flop","turn","river"),6):
            record = table(count,stage)
            if count%2:
                record = small(record)
            q=self.verified(bind(record))
            audit=q["baseline"]["squid79"]
            self.assertEqual(audit["remaining"],count-1)
            self.assertEqual(audit["payer_cost"],(count-1)*6*(4 if count%2 else 6))
            self.assertTrue(any(abs(a["squid_ev"])>1e-8 for a in q["actions"]))

    def test_exact_high_liability_and_split(self):
        for n in (0,1,3,6):
            # Heads up in the main pot, nine still present, n former winners away.
            q=self.verified(bind(closed(True),range(3,10),[f"x{j}" for j in range(n)]),exact=True)
            self.assertEqual(q["baseline"]["squid79"]["remaining"],1)
            self.assertAlmostEqual(q["actions"][1]["squid_ev"],(9+n)*36)
            q=self.verified(bind(closed(False),range(3,10),[f"x{j}" for j in range(n)]),exact=True)
            self.assertAlmostEqual(q["actions"][1]["squid_ev"],(9+n)*18)

    def test_away_nonsquid_and_suspension(self):
        one=self.verified(bind(table(8,"turn"),[3,4],["gone"],["away"]))
        for row in one["actions"]:
            self.assertAlmostEqual(row["squid_ev"],0.)
        two=bind(table(8,"turn"),[3,4],["gone"],["away","away2"])
        q=run(two,refine=False,samples=5)
        self.assertEqual(q["baseline"]["level"],"blocked")
        self.assertTrue(all(a["total_ev"] is None for a in q["actions"]))

    def test_nine_still_matches_previous_neutral_model(self):
        record=bind(table(9,"river"),[5,6,7,8,9])
        q=self.verified(record)
        for k in ("dynamic164","round_binding165"):
            del record["input_snapshot"]["replay"][k]
        previous=self.verified(record)
        for a,b in zip(q["actions"],previous["actions"],strict=True):
            for k in ("chip_ev","squid_ev","total_ev"):
                self.assertAlmostEqual(a[k],b[k])

    def test_cache_and_evidence_binding(self):
        def key(record):
            snap=record["input_snapshot"]
            return _round_key(snap["state"],snap["replay"])
        record=bind(table(8,"flop"),[5,6],["x"])
        self.assertNotEqual(key(record),key(bind(table(8,"flop"),[5,6],["y"])))
        self.assertNotEqual(key(record),key(bind(table(8,"flop"),[5,6],["y","z"])))
        q=self.verified(record)
        for k,v in (("source_sha256","0"*64),("frame",999)):
            broken=deepcopy(record)
            broken["input_snapshot"]["replay"][k]=v
            self.assertNotEqual(key(record),key(broken))
            self.assertEqual(run(broken,refine=False,samples=4)["baseline"]["level"],"blocked")
        q["baseline"]["squid79"]["payer_cost"]+=36
        self.assertEqual(verify(q,snapshot=record["input_snapshot"])["status"],"rejected")

    def test_badges_or_seats_cannot_be_guessed(self):
        for mutation in ("duplicate","foreign","masked","count","stale","conflict"):
            source=bind(table(8,"flop"))
            s,p=source["input_snapshot"]["state"],source["input_snapshot"]["replay"]
            pkt=p["dynamic164"]
            if mutation=="duplicate":
                pkt["seats"]["7"]=pkt["seats"]["3"]
            elif mutation=="foreign":
                pkt["seats"]["9"]="Q"
            elif mutation=="masked":
                s["squid_owners"][2]=None
            elif mutation=="conflict":
                s["squid_owners"][3]="present"
            elif mutation=="count":
                s["squid_remaining"]+=1
            else:
                pkt["revision"]+=1
            attach(SimpleNamespace(**s),p,pkt)
            self.assertEqual(run(source,refine=False,samples=4)["baseline"]["level"],"blocked")

    def test_164_departed_holder_real_ledger_and_clockwise_display(self):
        from tests.test_dynamic164 import DynamicEvidence
        from poker_ai_pro.offline_review.ranges import RouteAction
        from poker_ai_pro.seat_rules import positions_by_seat
        from unittest.mock import Mock
        frames = DynamicEvidence()
        frames.setUp()
        frames.pair(1,9,(4,5,6,8,9),3)
        frames.pair(2,(1,2,3,5,6,7,8,9),(5,6,8,9),3,cover=True)
        bets = (0,0,0,0,0,0,0,6,3)
        state = TableState(frames.index, "ok", evidence=frames.o.frame_id, hand_id=frames.st.hand_id,
                           street="preflop", dealer=1, hero_cards=("As","Ks"), visible_cards=(), pot=33,
                           seats=tuple(i in frames.seats for i in range(1,10)),
                           contributions=bets, stacks=(997,997,997,None,997,997,997,991,994),
                           hero_to_act=True, squid_owners=frames.st.squid_owners, squid_remaining=3)
        tracker = SimpleNamespace(balanced={"preflop":(bets,())}, collected={"preflop":24}, dynamic164=frames.d)
        route = tuple(RouteAction("preflop",i,"fold",evidence="1:2:reviewed") for i in (7,6,5,3,2))
        with TemporaryDirectory() as folder:
            runner = LiveG54(Path(folder)/"unused.sqlite","3/6","classic-squid")
            runner.contexts = Mock()
            record = runner.evaluate(state,observation=frames.o, tracker=tracker,route=route,
                        positions=positions_by_seat(1,frames.seats), source="a"*64,frame=3,
                        log_path=Path(folder)/"live.jsonl",scope="recording",identities=())
            runner.contexts.get.assert_not_called()
        self.assertEqual(record["ledger_status"],"READY")
        q = self.verified(record)
        details = q["baseline"]["squid79"]
        self.assertEqual(details["holders"],[5,6,8,9])
        view = build(q,q["actions"][0],record["input_snapshot"])
        self.assertIn("已持 2/3/5/6",view["summary"])
        self.assertIn("已持座位 2/3/5/6",view["detail"])
        self.assertIn("离座持鱼 1 人",view["detail"])
        self.assertIn("未持座位 1/4/8/9",view["detail"])
        self.assertEqual(details["holders"],[5,6,8,9])
