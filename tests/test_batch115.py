from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from poker_ai_pro import batch115 as batch


class Batch(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)

    def test_spawn_reproducible_and_replay(self):
        for squid in (False,True):
            kwargs=dict(seed=21,hands=3,batch_size=1,squid=squid,bb=4,
                        styles=[dict(style="tag",bluff=.25)]+["balanced"]*8)
            single=batch.run(**kwargs,workers=1,root=self.base/"一")
            double=batch.run(**kwargs,root=self.base/"二")
            self.assertEqual(dict(single,directory=None),dict(double,directory=None))
            self.assertEqual(sum(double["net"]),-double["rake"])
            replay=list(batch.replay(double))
            self.assertEqual(len(replay),double["hands"])
            self.assertEqual(sum(r.rake for _,r,_ in replay),double["rake"])
            if not squid:
                self.assertEqual([d.button for d,_,_ in replay],[1,9,8])
                self.assertEqual([sum(r.net[s] for _,r,_ in replay) for s in range(1,10)],double["net"])

    def test_atomic_recovery_and_no_clobber(self):
        def stop(n,total):
            if n==4:
                raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            batch.run(19,7,batch_size=2,workers=1,root=self.base,progress=stop)
        directory=next(self.base.iterdir())
        self.assertEqual(len(list(directory.glob("chunk*"))),2)
        sentinel=directory/".partial-foreign"
        sentinel.write_text("real",encoding="utf8")
        report=batch.resume_run(directory,workers=1)
        self.assertEqual(batch.run(19,7,batch_size=2,workers=1,root=self.base,resume=True),report)
        expected=batch.run(19,7,batch_size=2,workers=1,root=self.base/"ref")
        self.assertEqual(dict(expected,directory=None),dict(report,directory=None))
        with self.assertRaises(FileExistsError):
            batch.run(19,7,batch_size=2,workers=1,root=self.base)
        with self.assertRaises(FileExistsError):
            batch.publish(sentinel,dict(fake=1))
        self.assertEqual(sentinel.read_text(),"real")
        damaged=next(directory.glob("chunk*"))
        damaged.write_text("{}",encoding="utf8")
        with self.assertRaises(ValueError):
            batch.resume_run(directory,workers=1)
        self.assertEqual(damaged.read_text(),"{}")

    def test_reject_invalid_before_writing(self):
        for args in (dict(workers=0),dict(bb=3),dict(squid=1),dict(batch_size=0),
                     dict(styles=["unknown"]*9),dict(styles=["tag"]*8),
                     dict(stacks={1:300}),dict(styles=[dict(style="tag",trap=2)]*9)):
            with self.assertRaises(ValueError):
                batch.run(1,1,root=self.base,**args)
        self.assertEqual(list(self.base.iterdir()),[])

    def test_truncated_round_has_no_external_award(self):
        row=batch.run(17,2,root=self.base,squid=True,max_hands=1,workers=1)
        self.assertEqual(row["incomplete"],2)
        self.assertEqual(row["hands"],2)
        self.assertEqual(sum(row["net"]),-row["rake"])
