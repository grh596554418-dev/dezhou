"""Local training journal. Only this index is writable, never the indexed files."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3

from . import archive123, batch115 as batch
from .live_panel_version import LIVE_PANEL_VERSION

DATABASE = "training250.sqlite3"
APPLICATION = 0x5054524E
ROOTS = ("center135","engine121","runs","reports","archive123","dynamic167","drills254","reviews255","scans256","comparisons258")
REQUESTS = {"pause":b"training250-pause","stop":b"training250-stop"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,default=str)


def control(root,command):
    """Share the center's existing stop signal. Never remove an operator's own marker."""
    folder = archive123._root(root)/"center135"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"STOP"
    if command=="continue":
        with archive123.exclusive(folder):
            if path.exists():
                if path.is_symlink() or not path.is_file() or path.read_bytes() not in REQUESTS.values():
                    raise ValueError("已有其他来源的停止标记，已保留")
                path.unlink()
        print("已解除控制台停止标记。用原训练参数重新启动可续跑。")
        return
    if path.exists():
        raise ValueError("已有停止标记，未覆盖")
    with path.open("xb") as f:
        f.write(REQUESTS[command])
    print("已请求暂停" if command=="pause" else "已请求停止","已完成的断点将保留。")


@contextmanager
def database(root):
    root.mkdir(parents=True,exist_ok=True)
    path = root/DATABASE
    if path.is_symlink() or path.exists() and (not path.is_file() or path.stat().st_nlink!=1):
        raise ValueError("训练索引只能使用独立的本地文件")
    try:
        with closing(sqlite3.connect(path,timeout=10)) as db:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("BEGIN IMMEDIATE")
                app = db.execute("PRAGMA application_id").fetchone()[0]
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if app==0 and version==0 and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                    db.execute(f"PRAGMA application_id={APPLICATION}")
                    db.execute("PRAGMA user_version=1")
                    db.execute("""CREATE TABLE sessions(
                        id INTEGER PRIMARY KEY, task TEXT NOT NULL, folder TEXT NOT NULL,
                        training_version INTEGER NOT NULL, engine TEXT NOT NULL, engine_version TEXT NOT NULL,
                        config TEXT NOT NULL, settings TEXT NOT NULL, started TEXT NOT NULL,
                        ended TEXT, status TEXT NOT NULL, resumed_from INTEGER, outcome TEXT)""")
                    db.execute("CREATE INDEX task_sessions ON sessions(task,id)")
                    db.execute("""CREATE TABLE artifacts(
                        path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, size INTEGER NOT NULL,
                        mtime_ns INTEGER NOT NULL, indexed TEXT NOT NULL, session_id INTEGER)""")
                elif (app,version)!=(APPLICATION,1):
                    raise ValueError("该文件不是可兼容的训练索引，已保留原文件")
            yield db
    except sqlite3.Error as exc:
        raise RuntimeError(f"训练档案不可用 {exc}") from exc


def _index(db,root,folder,session_id=None):
    """Keep one row per immutable published file, including each completed checkpoint."""
    if not folder.is_dir() or folder.is_symlink():
        return 0,0
    added = invalid = 0
    with db:
        for path in folder.rglob("*.json"):
            try:
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    invalid += 1
                    continue
                key = path.relative_to(root).as_posix()
                stat = path.stat()
                prior = db.execute("SELECT * FROM artifacts WHERE path=?",(key,)).fetchone()
                if prior and prior["mtime_ns"]==stat.st_mtime_ns and prior["size"]==stat.st_size:
                    continue
                digest = batch._digest(batch.read(path))
                if prior and prior["sha256"]!=digest:
                    invalid += 1
                    continue
                cur = db.execute("INSERT OR IGNORE INTO artifacts VALUES(?,?,?,?,?,?)",
                                 (key,digest,stat.st_size,stat.st_mtime_ns,_now(),session_id))
                added += cur.rowcount
            except (ValueError,OSError,TypeError,KeyError):
                invalid += 1
    return added,invalid


class Session:
    def __init__(self,db,root,folder,ident):
        self.db,self.root,self.folder,self.ident = db,root,folder,ident
        self.finished = False

    def sync(self,folder=None):
        scope = self.folder if folder is None else Path(folder).resolve()
        if not scope.is_relative_to(self.folder):
            raise ValueError("训练索引范围与任务不符")
        return _index(self.db,self.root,scope,self.ident)

    def finish(self,status,result=None):
        if self.finished or status not in ("completed","paused","stopped","interrupted","failed"):
            raise ValueError("无效的训练结束状态")
        summary = {k:v for k,v in (result or {}).items() if k in
                   ("status","stage","cycles","actual_hands","complete","directory","summary",
                    "report_path","elapsed","hands","stop_seed","error")}
        marker = self.root/"center135"/"STOP"
        if status=="stopped" and marker.is_file() and not marker.is_symlink() and marker.read_bytes()==REQUESTS["pause"]:
            status="paused"
        self.sync()
        with self.db:
            self.db.execute("UPDATE sessions SET ended=?,status=?,outcome=? WHERE id=?",
                            (_now(),status,_json(summary),self.ident))
        self.finished = True
        # Reports are derived artifacts. Commit the training outcome first, even
        # when rendering fails or the destination has run out of space.
        try:
            engine=self.db.execute("SELECT engine FROM sessions WHERE id=?",(self.ident,)).fetchone()[0]
            if engine in ("train135","scan256","compare258") and status!="failed":
                from . import dashboard259
                paths=dashboard259.after_run(self.root,self.folder,engine,summary)
                if paths:
                    summary["report259"]=paths
                    with self.db:
                        self.db.execute("UPDATE sessions SET outcome=? WHERE id=?",(_json(summary),self.ident))
                    if engine=="train135" and result is not None:
                        result["report259"]=paths
        except (Exception,KeyboardInterrupt) as exc:
            print("训练记录已保存，附加报告未生成。可用 history-report 重试。",exc)


@contextmanager
def session(root,folder,config,*,engine,settings=None):
    root,folder = Path(root).expanduser().resolve(),Path(folder).expanduser().resolve()
    name = folder.relative_to(root).as_posix()
    if name==".":
        raise ValueError("请使用独立训练子目录")
    version = config.get("rules")
    if not version:
        from .training121 import _rules
        version = _rules()
    task = batch._digest([name,engine,version,_json(config)])
    # A killed process cannot keep the OS lock. Reconcile only this exact task.
    with archive123.exclusive(root/".locks250"/task), database(root) as db:
        with db:
            last = db.execute("SELECT id,status FROM sessions WHERE task=? ORDER BY id DESC LIMIT 1",
                              (task,)).fetchone()
            if last and last["status"]=="running":
                db.execute("UPDATE sessions SET status='interrupted',outcome=? WHERE id=?",
                           (_json(dict(detected_at=_now())),last["id"]))
            parent = last["id"] if last and last["status"]!="completed" else None
            entry = db.execute("""INSERT INTO sessions(task,folder,training_version,engine,engine_version,
                config,settings,started,status,resumed_from) VALUES(?,?,?,?,?,?,?,?,'running',?)""",
                (task,name,LIVE_PANEL_VERSION,engine,str(version),_json(config),_json(settings or {}),_now(),parent))
        current = Session(db,root,folder,entry.lastrowid)
        try:
            current.sync()
            yield current
        except BaseException as exc:
            if not current.finished:
                current.finish("interrupted" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else "failed",
                               {"error":type(exc).__name__})
            raise
        if not current.finished:
            current.finish("interrupted")


def catalog(root=None,limit=20):
    """Refresh the index using only public training envelopes, never the history DB."""
    root = archive123._root(root)
    batch.integer("查询条数",limit,1,1000)
    with database(root) as db:
        for item in db.execute("SELECT id,task FROM sessions WHERE status='running'").fetchall():
            # Record discovery time separately. A crash has no known finish time.
            if len(item["task"])!=64 or any(c not in "0123456789abcdef" for c in item["task"]):
                continue
            try:
                with archive123.exclusive(root/".locks250"/item["task"]),db:
                    db.execute("UPDATE sessions SET status='interrupted',outcome=? WHERE id=? AND status='running'",
                               (_json(dict(detected_at=_now())),item["id"]))
            except RuntimeError:
                continue  # locked by a live worker
        scans = [_index(db,root,root/name) for name in ROOTS]
        return dict(path=str(root/DATABASE),added=sum(s[0] for s in scans),invalid=sum(s[1] for s in scans),
                    total=db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0],
                    sessions=[dict(row) for row in db.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT ?",(limit,))],
                    files=[dict(row) for row in db.execute("SELECT * FROM artifacts ORDER BY mtime_ns DESC LIMIT ?",(limit,))])


def show(root=None,limit=20):
    data = catalog(root,limit)
    print("训练档案",data["path"])
    print(f"已收录 {data['total']} 份记录，本次新增 {data['added']}，校验异常 {data['invalid']}")
    labels = dict(completed="已完成",paused="已暂停",stopped="已停止",running="运行中",
                  interrupted="异常中断",failed="失败")
    for row in data["sessions"]:
        print(f"#{row['id']} V{row['training_version']} {row['engine']} {labels[row['status']]}",
              row["started"],row["ended"] or "结束时间未知",row["folder"])
        print("引擎指纹",row["engine_version"],"配置",row["config"],"本次设置",row["settings"])
    for item in data["files"]:
        print(item["path"],item["sha256"][:12])
    return data
