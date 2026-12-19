import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock
from poker_ai_pro.offline_review import review157 as review,round157
from tests.test_squid86 import view


class Review157(TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)

    def write(self,name,rows):
        (self.root/name).write_text("".join(json.dumps(x)+"\n" for x in rows))

    def test_private_fields_not_in_clip_index(self):
        p = NS(args=NS(game="classic-squid"),identities=NS(changed_seats={6},room_changed=False),
               recording=NS(count=4,video=self.root/"video.mp4"),latency_stream=Mock())
        obs = view(1)
        state = NS(hand_id="private",evidence=obs.frame_id,status="ok")
        for _ in (1,2):
            round157.collect(p,obs,state,None,False)
        self.assertEqual(p.latency_stream.submit.call_count,1)
        payload = p.latency_stream.submit.call_args.args[1]
        self.assertNotIn("private",str(payload))
        self.assertNotIn("P1",str(payload))
        self.assertNotIn("522201",str(payload))
        self.assertEqual(payload["changed"],[6])

    def test_round_timeline_filters_reset_and_gaps(self):
        def hand(serial,held,dealt,**extra):
            return dict(schema=157,serial=serial,frame=serial*20,holders=list(range(1,held+1)),
                        dealt=list(range(1,dealt+1)),remaining=8-held,covered=[],**extra)
        self.write("round157.jsonl",[hand(1,6,6),hand(2,7,8),hand(3,0,9),hand(4,2,9,changed=[2])])
        data = review.index(self.root)
        self.assertEqual(len(review.select(data,"6人发牌")),1)
        self.assertEqual(len(review.select(data,"8人发牌",40,40)),1)
        text,_ = review.render(data)
        for hint in ("疑似重置","换人信号","新增持鱼席 7","00:10.0"):
            self.assertIn(hint,text)
        with self.assertRaises(ValueError):
            review.select(data,"读屏",5,2)

    def test_old_recording_requires_ready_ledger(self):
        replay = dict(frame=10,game="classic-squid",legal_rule_profile=dict(clockwise_dealt_seats=list(range(1,9))))
        row = dict(ledger_status="READY",input_snapshot=dict(replay=replay))
        self.write("p2g54_decisions.jsonl",[row])
        self.assertEqual(len(review.select(review.index(self.root),"8人发牌")),1)
        self.write("p2g54_decisions.jsonl",[dict(row,ledger_status="blocked")])
        self.assertEqual(review.index(self.root)["rows"],[])

    def test_filter_sanitizes_raw_message(self):
        self.write("errors136.jsonl",[dict(schema=136,recorded_frame=8,reasons=["money_conflict","raw secret"])])
        self.write("training_advice.jsonl",[dict(frame=6,decision=dict(status="ready"),ev95=dict(causes149=dict(high_risk=[2])))])
        q = review.index(self.root)
        self.assertEqual([x["frame"] for x in q["rows"]],[6,8])
        self.assertNotIn("secret",str(q))
