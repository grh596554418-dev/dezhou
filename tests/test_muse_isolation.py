from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from poker_ai_pro.history import response_models as models
from poker_ai_pro.history import store


class ResponseModelIsolationTests(TestCase):
    def test_snapshot_and_read_only_fallback_exclude_holdout(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.sqlite"
            with store.transaction(path):
                pass
            eligible = {"source_sha256": "eligible"}
            held = {"source_sha256": next(iter(models.HELD_OUT_SOURCES))}
            replay = dict(source_sha256="replay", table_id="table", hand_id="1",
                          timestamp="2099-01-01T00:00:00+00:00")
            with patch.object(models, "scan", return_value=[held, eligible]), patch.object(
                models, "first_large_rows", side_effect=lambda rows: rows
            ):
                with closing(store.connect(path, read_only=True)) as db:
                    self.assertEqual(models.snapshot(db)["rows"], [eligible])
                self.assertEqual(models.ResponseModelSession().pin(path, replay)["rows"], [eligible])

    def test_first_refresh_keeps_pre_import_model_in_use(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.sqlite"
            before = dict(model_id="before", rows=[])
            after = dict(model_id="candidate", rows=[{"source_sha256": "new"}])
            with store.transaction(path) as db, patch.object(models, "snapshot", return_value=after):
                self.assertEqual(models.refresh(db, before), "candidate")
                self.assertEqual(models.read(db, models.CANDIDATE)[0]["model_id"], "candidate")
            replay = dict(source_sha256="replay", table_id="table", hand_id="2",
                          timestamp="2099-01-01T00:00:00+00:00")
            self.assertEqual(models.ResponseModelSession().pin(path, replay)["model_id"], "before")


