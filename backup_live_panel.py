"""Create and verify a numbered backup of the live panel and its SQLite databases."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION


ROOT = Path(__file__).resolve().parent
DATABASES = ("poker_ai_pro_history.sqlite", "poker_ai_pro_replay.sqlite", "poker_ai_pro_pending.sqlite")
DIRS = ("poker_ai_pro", "tests", "assistant_board_templates", "assistant_name_templates",
        "assistant_squid_templates")
FILES = ("audit_training_display_v44.py", "summarize_v44_display.py", "compare_training_sizing.py", "audit_latest_training.py", "compare_phase2_v42.py", "compare_phase3_v43.py", "compare_v41_dec08.py", "build_dec08_boundary_review.py", "scan_dec08_timeline.py", "read_dec08_candidate_frames.py", "build_v39_boundary_index.py", "compare_v39_boundaries.py", "cache_latest_training.py", "verify_v36_holdout.py", "summarize_v36_boundaries.py", "compare_v37_stages.py", "audit_training_session.py", "summarize_training_audit.py", "OFFLINE_TREE_V21.md", "OFFLINE_SOLVER_V20.md", "AGENTS.md", "README_POKER_AI_PRO.md", "Poker_AI_Pro_Live.bat", "Poker_AI_Pro_Training.bat", "Poker_AI_Pro_LDPlayer_Training.bat",
         "assistant_digit_templates.npz", "backup_live_panel.py",
         "poker_assistant.py", "table_reader.py", "replay_turn_probe.py",
         "verify_g54_replay.py", "verify_g54_math.py", "verify_g54_preflop_approx.py", "verify_g54_baseline.py", "verify_g54_large_responses.py", "verify_g54_model_update.py", "verify_g54_followup.py", "verify_g54_hand_response.py",
         "import_232726_reviewed.py",
         "poker_ai_pro_reports/history_232726_review.json",
         "poker_ai_pro_reports/solver_request_1664.json",
         "poker_ai_pro_reports/solver_request_1129_river.json")


def source_files():
    # Include the regression dependencies omitted by earlier panel-only archives.
    manifest = ROOT / "base1_test_assets.txt"
    yield manifest
    for name in manifest.read_text(encoding="utf8").splitlines():
        path = (ROOT/name).resolve(strict=True)
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("Unexpected test fixture path")
        yield path
    for name in FILES:
        yield ROOT / name
    yield from ROOT.glob("*_reference.png")
    for name in DIRS:
        yield from (path for path in (ROOT / name).rglob("*")
                    if path.is_file() and "__pycache__" not in path.parts
                    and path.suffix not in {".pyc", ".pyo"})


def snapshot_database(name, destination):
    path = ROOT / name
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(destination)) as result:
            source.backup(result)
            if result.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError(f"SQLite integrity check failed: {name}")
            if result.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError(f"SQLite foreign key check failed: {name}")


def main():
    directory = ROOT / "panel_backups"
    directory.mkdir(exist_ok=True)
    output = directory / f"Poker_AI_Pro_Live_v{LIVE_PANEL_VERSION}.zip"
    if output.exists():
        raise FileExistsError(f"Release already backed up: {output}")
    with TemporaryDirectory(prefix="build-", dir=directory) as temporary:
        working = Path(temporary)
        archive = working / output.name
        hashes = {}
        with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
            sources = {path.relative_to(ROOT).as_posix(): path for path in source_files()}
            for name in DATABASES:
                sources[name] = working / name
                snapshot_database(name, sources[name])
            for name, path in sorted(sources.items()):
                data = path.read_bytes()
                hashes[name] = sha256(data).hexdigest()
                bundle.writestr(name, data)
            bundle.writestr("SHA256SUMS.txt", "".join(f"{checksum}  {name}\n"
                                                    for name, checksum in hashes.items()))
        with ZipFile(archive) as bundle:
            if bundle.testzip() is not None or any(
                    sha256(bundle.read(name)).hexdigest() != checksum for name, checksum in hashes.items()):
                raise ValueError("Backup ZIP verification failed")
        archive.rename(output)
    print(f"{output} ({len(hashes)} verified files)")
    print(f"SHA-256 {sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
