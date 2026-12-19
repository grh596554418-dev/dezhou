from contextlib import closing
from unittest.mock import patch
from poker_ai_pro.history import store
from poker_ai_pro.offline_review import recovery144
from tests.test_live141 import Fixture,push


class Recovery144(Fixture):
    def broken(self,after):
        worker=self.start()
        publish=recovery144.files.publish
        def fault(path,data):
            if path.name.startswith("done-"):
                raise OSError("after commit")
            return publish(path,data)
        context=(patch.object(recovery144.files,"publish",side_effect=fault) if after else
                 patch.object(recovery144,"commit",side_effect=OSError("before commit")))
        with context:
            for i in range(6):
                push(worker,i)
            self.assertTrue(worker.finish()["error"])
        return worker.folder

    def test_before_commit_new_recording_recovers_once(self):
        folder=self.broken(False)
        worker=self.start("next")
        self.assertEqual(worker.finish()["recovery"]["recovered"],1)
        self.assertTrue((folder/"done-00000001.json").exists())
        self.assertEqual(recovery144.recover(self.root,self.history)["recovered"],0)

    def test_after_commit_missing_ack_never_duplicates(self):
        self.broken(True)
        result=recovery144.recover(self.root,self.history)
        self.assertEqual((result["recovered"],result["skipped"]),(0,1))
        with closing(store.connect(self.history,read_only=True)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM hands").fetchone()[0],1)

    def test_damaged_ticket_not_replayed(self):
        folder=self.broken(False)
        next(folder.glob("ready-*.json")).write_text("{}",encoding="utf8")
        self.assertEqual(recovery144.recover(self.root,self.history)["failed"],1)
        with closing(store.connect(self.history,read_only=True)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM hands").fetchone()[0],0)
