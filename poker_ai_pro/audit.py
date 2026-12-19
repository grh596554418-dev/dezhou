"""Read-only structural evidence for legacy databases and their ZIP containers."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import shutil
import sqlite3
import stat
from tempfile import TemporaryDirectory
import zipfile
import zlib

from . import __version__


DB_EXTENSIONS = {".db", ".sqlite", ".sqlite3"}
BACKUP_MEMBERS = {
    "project/poker_source.db", "project/poker.sqlite",
    "project/poker_complete.sqlite", "project/poker_rebuilt.sqlite",
}
NORMALIZED_DATABASES = {"poker.sqlite", "poker_complete.sqlite", "poker_rebuilt.sqlite"}
MAX_MEMBER = 256 * 1024 * 1024
MAX_EXPANDED = 2 * 1024 * 1024 * 1024
MAX_MEMBERS = 25_000
SCHEMA_SQL = "SELECT type, name, tbl_name, sql FROM sqlite_schema ORDER BY type, name"
COUNT_SQL = {
    "hands": "SELECT COUNT(*) FROM hands",
    "players": "SELECT COUNT(*) FROM players",
    "hand_players": "SELECT COUNT(*) FROM hand_players",
    "actions": "SELECT COUNT(*) FROM actions",
}


class AuditError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def hash_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_standalone(path):
    for suffix in ("-wal", "-shm", "-journal"):
        if Path(str(path) + suffix).exists():
            raise AuditError("sqlite_sidecar_present", f"Use a closed standalone copy: {path.name}{suffix} exists.")


def read_sqlite(path, report, logical_name):
    report["sqlite_open_mode"] = "mode=ro&immutable=1"
    report["sql"] = ["PRAGMA query_only=ON", "PRAGMA integrity_check", SCHEMA_SQL]
    require_standalone(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        integrity = [row[0] for row in db.execute("PRAGMA integrity_check")]
        report["integrity_check"] = integrity
        if integrity != ["ok"]:
            raise AuditError("sqlite_integrity_failed", "SQLite integrity_check did not return ok.")
        schema = [dict(type=kind, name=name, table=table, sql=sql)
                  for kind, name, table, sql in db.execute(SCHEMA_SQL)]
        report["schema"] = schema
        tables = {item["name"] for item in schema if item["type"] == "table"}
        if not {"hands", "hand_players", "actions"} <= tables:
            raise AuditError("unsupported_schema", "Missing hands, hand_players, or actions table.")
        queries = COUNT_SQL.copy()
        basis = "players table row count"
        if "players" not in tables:
            if logical_name in NORMALIZED_DATABASES:
                raise AuditError("unsupported_schema", "A normalized project database requires players.")
            columns_sql = "PRAGMA table_info(hand_players)"
            report["sql"].append(columns_sql)
            if "player_name" not in {row[1] for row in db.execute(columns_sql)}:
                raise AuditError("unsupported_schema", "Missing both players and hand_players.player_name.")
            queries["players"] = "SELECT COUNT(DISTINCT player_name) FROM hand_players"
            basis = "distinct non-NULL hand_players.player_name"
        report["sql"].extend(queries.values())
        counts = {key: db.execute(query).fetchone()[0] for key, query in queries.items()}
    require_standalone(path)
    report["counts"] = counts
    report["player_count_basis"] = basis


def checked_members(archive):
    members = archive.infolist()
    if len(members) > MAX_MEMBERS:
        raise AuditError("zip_limit_exceeded", "Too many ZIP members.")
    seen = set()
    total = 0
    for info in members:
        name = info.orig_filename
        trimmed = name.rstrip("/")
        parts = trimmed.split("/")
        if (not trimmed or "\\" in name or "\x00" in name or ":" in name
                or PureWindowsPath(name).anchor or any(part in {"", ".", ".."} for part in parts)):
            raise AuditError("unsafe_zip_member", f"Unsafe ZIP member: {name!r}")
        key = trimmed.casefold()
        if key in seen or stat.S_ISLNK(info.external_attr >> 16):
            raise AuditError("unsafe_zip_member", f"Duplicate or linked ZIP member: {name!r}")
        seen.add(key)
        total += info.file_size
        if info.file_size > MAX_MEMBER or total > MAX_EXPANDED:
            raise AuditError("zip_limit_exceeded", "ZIP expanded size exceeds the configured limit.")
    return members


def read_zip(path, report, expect_backup):
    with zipfile.ZipFile(path) as archive:
        members = checked_members(archive)
        report["member_count"] = len(members)
        report["members"] = [
            {"path": entry.filename, "size": entry.file_size,
             "compressed_size": entry.compress_size, "crc32": f"{entry.CRC:08x}"}
            for entry in members
        ]
        bad = archive.testzip()
        if bad is not None:
            raise AuditError("invalid_zip", f"CRC failed for {bad!r}.")
        if expect_backup and "backup_manifest.json" in archive.namelist():
            info = archive.getinfo("backup_manifest.json")
            if info.file_size > 1024 * 1024:
                raise AuditError("invalid_manifest", "The backup manifest exceeds 1 MiB.")
            try:
                manifest = json.loads(archive.read(info))
                if not isinstance(manifest, dict):
                    raise ValueError("Expected a JSON object.")
            except ValueError as exc:
                raise AuditError("invalid_manifest", str(exc)) from exc
            report["backup_manifest_unavailable"] = {
                key: manifest[key] for key in ("earlier_archives_unavailable", "earlier_sessions_unavailable")
                if key in manifest
            }
        databases = [entry for entry in members if not entry.is_dir()
                     and PurePosixPath(entry.filename).suffix.lower() in DB_EXTENSIONS]
        database_names = {entry.filename for entry in databases}
        report["missing_members"] = sorted(BACKUP_MEMBERS - database_names) if expect_backup else []
        if has_sqlite_sidecars(members, databases):
            raise AuditError("sqlite_sidecar_present", "ZIP includes SQLite sidecars for a database.")
        report["databases"] = results = []
        with TemporaryDirectory(prefix="poker-pro-audit-") as directory:
            for index, entry in enumerate(databases):
                # The destination is generated locally and never uses the archive path.
                isolated = Path(directory) / f"{index}.sqlite"
                with archive.open(entry) as source, isolated.open("xb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                results.append(audit_source(isolated, member=entry.filename))
        if not databases or report["missing_members"]:
            raise AuditError("missing_zip_members", "Expected SQLite member(s) not found.")
        if any(item["status"] != "ok" for item in results):
            raise AuditError("invalid_database_member", "One or more SQLite members failed audit.")


def has_sqlite_sidecars(members, databases):
    database_names = {entry.filename.casefold() for entry in databases}
    for entry in members:
        name = entry.filename.casefold()
        if any(name.endswith(suffix) and name.removesuffix(suffix) in database_names
               for suffix in ("-wal", "-shm", "-journal")):
            return True
    return False


def audit_source(path, *, expect_backup=False, member=None):
    path = path.resolve()
    report = {"path": str(path) if member is None else member, "status": "ok",
              "sha256": None, "sha256_after": None, "bytes_unchanged": None}
    try:
        report["sha256"] = hash_file(path)
        report["size"] = path.stat().st_size
        extension = path.suffix.lower()
        if expect_backup and extension != ".zip":
            raise AuditError("unsupported_input", "An expected backup must be a ZIP file.")
        if extension == ".zip":
            read_zip(path, report, expect_backup)
        elif extension in DB_EXTENSIONS:
            read_sqlite(path, report, PurePosixPath(member).name if member else path.name)
        else:
            raise AuditError("unsupported_input", "Expected a SQLite database or ZIP file.")
    except AuditError as exc:
        report.update(status=exc.status, error=str(exc))
    except FileNotFoundError as exc:
        report.update(status="missing_file", error=str(exc))
    except (zipfile.BadZipFile, EOFError, zlib.error, NotImplementedError, RuntimeError) as exc:
        report.update(status="invalid_zip", error=str(exc))
    except sqlite3.Error as exc:
        report.update(status="sqlite_error", error=str(exc))
    except OSError as exc:
        report.update(status="io_error", error=str(exc))
    if report["sha256"] is not None:
        try:
            report["sha256_after"] = hash_file(path)
            report["bytes_unchanged"] = report["sha256"] == report["sha256_after"]
        except OSError:
            report["bytes_unchanged"] = False
        if not report["bytes_unchanged"]:
            # The queries no longer have a verifiable source snapshot.
            report.pop("counts", None)
            report.pop("databases", None)
            report.update(status="source_changed", error="Source bytes changed or became inaccessible.")
    return report


def audit(paths, original_zip=None):
    sources = [audit_source(path, expect_backup=path.name.lower().startswith("poker_backup_"))
               for path in paths]
    original = audit_source(original_zip) if original_zip is not None else None
    if original is not None and original_zip.suffix.lower() != ".zip":
        original = {"path": original["path"], "status": "unsupported_input",
                    "error": "The original upload must be supplied as a ZIP."}
    structural_ok = bool(sources or original) and all(item["status"] == "ok"
                                                     for item in sources + ([original] if original else []))
    limitations = ["Counts describe rows in each local source. Historical notes are review leads.",
                   "Hand-level evidence, cross-source duplicates and settlement variance were not reviewed."]
    if original is None or original["status"] != "ok":
        limitations.append("The original uploaded ZIP bytes could not be verified.")
    else:
        limitations.append("The relationship between the original upload and any backup has not been established.")
    return {
        "version": __version__, "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "structural_audit": "ok" if structural_ok else "incomplete",
        "data_audit": "incomplete", "hand_rule_verification": "incomplete",
        "sources": sources, "original_upload": original or {"status": "not_provided"},
        "limitations": limitations,
    }
