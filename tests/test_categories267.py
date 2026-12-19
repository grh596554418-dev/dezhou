"""Recording outcomes are disjoint, independent of the import decision."""
from unittest import TestCase

from poker_ai_pro.offline_review import report263, session185


class Categories267(TestCase):
    def setUp(self):
        self.state=dict(video_sha256="capture",frames_sha256="clock",total=1000)
        self.rows=[]
        self.primary=dict(self.state,groups=[])

    def add(self,status="pending",*,reasons=(),opened=False,terminal=True,reason="待审"):
        n=len(self.rows)+1
        key=90+n
        start=n*30
        end=start+15
        part=dict(id=key,start=start,end=end,status=status,reasons=list(reasons),
                  terminal=[end,end+1] if terminal else [])
        self.primary["groups"].append(dict(parts=[part]))
        group=dict(number=n,parts=[key],digests=["digest"],start=start,end=end)
        if opened:
            group["opening"]=dict(opening=start)
        self.rows.append(report263._row(group,dict(status=status,reason=reason,
                         history_id=n if status in ("inserted","confirmed","duplicate") else None),"whole"))
        return part

    def report(self):
        return report263._pack(self.state,self.primary,self.rows)

    def test_partition_and_compatibility(self):
        self.add(reasons=["opening_missing"])
        self.add("inserted")
        self.add("duplicate")
        self.add("confirmed")
        self.add(opened=True)
        self.add("blocked",opened=True,reason="历史覆盖核验未通过，历史行动增量或退回不符")
        self.add("blocked",reason="二次复读未确认玩法，保留待审")
        self.add(reasons=["end_of_video_without_settlement"],opened=True,terminal=False)
        report=self.report()
        counts=report["counts"]
        self.assertEqual([r["category"] for r in report["groups"]],
                         ["missing_opening","inserted","existing","existing","complete_pending",
                          "conflict","unclassified","unfinished"])
        self.assertEqual((counts["pending"],counts["blocked"],counts["held"]),(3,2,5))
        self.assertEqual((counts["existing"],counts["inserted"]),(2,1))
        self.assertEqual(sum(counts[k] for k in session185._CATEGORIES),len(self.rows))
        text=session185.summary263(counts,False)
        for label in ("新增 1 手","已在库 2 手","完整待审 1 手","缺开局 1 手",
                      "结尾未结算 1 手","冲突 1 手","未分类 1 手"):
            self.assertIn(label,text)
        self.assertIn("起止残局",session185._final(self.rows[0])[0])

    def test_uncertain_or_contradictory_boundaries(self):
        self.add(reasons=["opening_missing"],opened=True)
        self.add(reasons=["opening_missing"])
        self.add(reasons=["end_of_video_without_settlement"],terminal=False)
        self.add(reason="开局缺失，录像结束")
        self.add(opened=True,terminal=False)
        self.add(opened=True)["terminal"]=[500,500]
        self.add("blocked",reason="未见冲突，来源已留出")
        self.add(reasons=["end_of_video_without_settlement"],terminal=True)
        self.assertEqual(self.report()["counts"]["unclassified"],8)

    def test_original_receipt_and_source_binding(self):
        part=self.add("blocked",reason="身份未核实，暂缓写库")
        part.update(basis="observed_route_and_receipt",receipt=[46,47])
        self.assertEqual(self.report()["counts"]["complete_pending"],1)
        self.rows[0]["evidence"]["source_mismatch"]=True
        self.assertEqual(self.report()["counts"]["unclassified"],1)
        self.primary["frames_sha256"]="other"
        with self.assertRaises(ValueError):
            self.report()

    def test_legacy_receipt_has_no_assumed_conflicts(self):
        text=session185.summary263(dict(inserted=0,existing=1,pending=2,blocked=1),True,True)
        self.assertIn("只读核对",text)
        self.assertIn("待审 2 手",text)
        self.assertIn("拦截 1 手",text)
        self.assertNotIn("冲突",text)
