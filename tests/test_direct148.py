from contextlib import closing
from unittest.mock import patch
from poker_ai_pro.history import store
from poker_ai_pro.offline_review import reconcile145 as api
from tests.test_live141 import Fixture,SeatIdentity,sample,replace,Field,Image,audit141
import json
def direct(i):
    # Button 3. Raise at frame 1 then one explicit fold per frame, seats 8 to 1.
    obs,state=sample(1 if i==0 else 2 if i<9 else 3 if i==9 else i-6)
    fields=dict(obs.fields,surface=Field("table",1.))
    if i:
        fields["hand.action_labels"]=Field(tuple("fold" if s>=10-i else None for s in range(1,9))+("raise",),.9)
    return replace(obs,fields=fields,capture_ns=(i+1)*100_000_000,source_id="desktop",frame_id=f"live:{i}"),state
class Direct:
    def apply(self,obs):
        _,st=direct(int(obs.frame_id.split(":")[-1]))
        return replace(st,table_id=obs.fields["table_id"].value,evidence=obs.frame_id)
def play(w):
    rows=tuple(SeatIdentity(status="known",name=f"Seat-{s}",player=s) for s in range(1,10))
    for i in range(13):
        obs,_=direct(i)
        with Image.new("RGB",(20,30),(1,2,i)) as image:
            w.submit(i,image,obs,rows,stamp=obs.capture_ns)
    return w.finish()


class Direct148(Fixture):
    def states(self):
        with closing(store.connect(self.history,read_only=True)) as db:
            return [r[0] for r in db.execute("SELECT review_status FROM hands")]

    def test_direct_evidence_without_repaired_route(self):
        from poker_ai_pro.offline_review.archive82 import verified_ids
        with patch.object(audit141,"StateTracker",Direct):
            self.w=self.start("direct",capacity=16)
            self.assertEqual(play(self.w)["inserted"],1)
            sealed=self.start("video",capacity=16)
            self.assertEqual(play(sealed)["skipped"],1)
        with closing(store.connect(self.history,read_only=True)) as db:
            row=db.execute("SELECT raw_json FROM hands").fetchone()
            self.assertNotIn("proof93",json.loads(row[0]))
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE kind<>'refund' AND provenance!='imported'").fetchone()[0],0)
        cfg=api.configure(self.w.video,sealed.archive,self.history)
        ids=verified_ids(sealed.archive,13)
        result=api.reconcile(self.w.video,sealed.archive,self.history,ids,sealed.scope.check,cfg,(),sealed.scope.clock)
        self.assertEqual(result["reconciliation145"]["confirmed"],1)
        self.assertEqual(self.states(),["verified"])
