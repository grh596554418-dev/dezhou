"""Recorded identity proof and transactional exact matching in temporary histories."""
from contextlib import closing
from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.history import store
from poker_ai_pro.observation import Field
from poker_ai_pro.offline_review import receipt142, roster262 as roster
from poker_ai_pro.offline_review.identities import SeatIdentity
from tests import test_import183 as importer, test_recording82 as recording


def frame(name=None,manual=False,second="原名"):
    return (0,[dict(name=name,raw=None,manual=manual),dict(name=second,raw=None,manual=False)])


class HandRoster(TestCase):
    def test_locked_text_and_single_frame_cannot_create(self):
        rows = [frame("疑似新名")]*12
        new = (1,3,"疑似新名",94,94.,False)
        for scan in [[],[new,new],[(1,i,"疑似新名",12,71.,False) for i in range(4)]]:
            out = roster._resolve(rows,{"原名":"原名"},[1,2],0,11,scan)
            self.assertEqual(out["missing"],[1])
        good = roster._resolve(rows,{"原名":"原名"},[1,2],0,11,[new,(1,10,*new[2:])])
        self.assertEqual(good["status"],"verified")
        self.assertEqual(store.digest(good),store.digest(json.loads(json.dumps(good))))

    def test_conflicts_alias_and_future_correction(self):
        labels = {"原名":"原名","别名":"原名","另一人":"另一人"}
        rows = [frame(),frame("新姓名",True),frame("另一个新姓名",True)]
        for stop,status in enumerate(("pending","verified","pending")):
            out = roster._resolve(rows,labels,[1,2],0,stop,[])
            self.assertEqual(out["status"],status)
        out = roster._resolve([frame("别名")],labels,[1,2],0,0,[])
        self.assertEqual(out["missing"],[1,2])
        out = roster._resolve([frame("别名",second="另一人")],labels,[1,2],0,0,[])
        self.assertEqual((out["names"][1],out["canonical"][1]),("别名","原名"))
        conflict = [(1,i,"阅读甲" if i<2 else "阅读乙",92,93.,False) for i in range(4)]
        self.assertEqual(roster._resolve([frame()]*4,labels,[1],0,3,conflict)["missing"],[1])

    def test_no_placeholder_or_action_or_bad_ocr(self):
        for text in ("", " ", "座位9","Seat-3","玩家7","跟注","all-in","跟注150","?","待确认","未知","�"):
            self.assertFalse(roster.usable(text),text)
            out = roster._resolve([frame(text,True)],{},[1],0,0,[])
            self.assertEqual(out["missing"],[1])
        for text in ("+-FinG@w","Q","FMM","12345"):
            self.assertFalse(roster._automatic(text),text)

    def prepare(self,names):
        setup=importer.Import183()
        self.addCleanup(setup.doCleanups)
        with patch.object(recording,"SEATS",names):
            return setup.prepare()

    def test_bound_recording_alias_and_similar_manual_new(self):
        names = recording.SEATS.copy()
        names[0] = SeatIdentity(name="曾用名")
        names[-1] = SeatIdentity(name="Test10",manual=True)
        case = self.prepare(names)
        with store.transaction(case.history) as db:
            store.confirm_alias(db,"wepoker","曾用名","Test1","reviewed")
            self.assertEqual(store.resolve(db,"wepoker","Test10")["status"],"ambiguous")
        self.assertEqual(case.process()["inserted"],1)
        with closing(store.connect(case.history,read_only=True)) as db:
            people=dict(db.execute("SELECT r.observed_name,p.canonical_name FROM roster r "
                                   "JOIN players p ON r.player_id=p.id"))
            self.assertEqual((people["曾用名"],people["Test10"]),("Test1","Test10"))
            self.assertEqual(db.execute("SELECT count(*) FROM players").fetchone()[0],10)
        self.assertEqual(case.process()["inserted"],0)

    def test_native_proof_used_and_bound_to_source_seat_and_clock(self):
        names = recording.SEATS.copy()
        names[-1] = SeatIdentity(raw="bad?")
        case = self.prepare(names)
        def compact(*args):
            obs = recording.observe(*args)
            return replace(obs,fields={**obs.fields,"layout.table_variant":Field("compact",.99)})
        scan = [(9,i,"Test10",92,95.,False) for i in (2,6)]
        with patch.object(roster,"_native",return_value=[(9,i,None) for i in (2,6)]), \
                patch.object(roster,"_read_chips",return_value=scan):
            result=case.process(reader=compact)
        self.assertEqual(result["inserted"],1,result)
        with closing(store.connect(case.history,read_only=True)) as db:
            raw = json.loads(db.execute("SELECT raw_json FROM hands").fetchone()[0])
            self.assertEqual(db.execute("SELECT observed_name FROM roster WHERE seat=9").fetchone()[0],"Test10")
        check = receipt142._new_name_verified
        self.assertTrue(check(raw,raw["sha256"],9,"Test10"))
        self.assertFalse(check(raw,"wrong",9,"Test10"))
        self.assertFalse(check(raw,raw["sha256"],8,"Test10"))
        raw["roster262"]["evidence"]["9"]["frames"][1]=raw["terminal_frames"][0]
        self.assertFalse(check(raw,raw["sha256"],9,"Test10"))
