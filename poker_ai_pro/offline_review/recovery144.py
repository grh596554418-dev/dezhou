"""Replay only sealed hand tickets from known sibling recording directories."""
from pathlib import Path

from .. import batch115 as files
from ..archive123 import exclusive
from .receipt142 import commit,Pending


def finalize(folder,ticket,history):
    proof=files.read(ticket)
    marker=folder/f"done-{proof['id']:08}.json"
    if marker.exists():
        prior=files.read(marker)
        if prior["digest"]!=files._digest(proof):
            raise ValueError("已提交凭证发生变化")
        return dict(inserted=0,skipped=1)
    counts=commit(folder,ticket,history)
    files.publish(marker,dict(digest=files._digest(proof),counts=counts))
    return counts


def recover(parent,history,*,skip=None):
    """Missing acknowledgements are retried via the original transactional guard."""
    parent,history=Path(parent).resolve(),Path(history).resolve()
    result=dict(recovered=0,skipped=0,pending=0,failed=0,active=0)
    for folder in parent.glob("*/audit141"):
        if (folder==skip or folder.is_symlink() or folder.parent.is_symlink()
                or not folder.is_dir() or folder.resolve()!=folder):
            continue
        try:
            if (folder/"complete144.json").is_file() or (folder/"reconciliation145.json").is_file():
                continue
            config=files.read(folder/"source.json")
            if config.get("history")!=str(history) or not (folder/"scratch.sqlite").is_file():
                continue
            if (folder/"scratch.sqlite").is_symlink():
                raise ValueError("Unexpected database link")
            with exclusive(folder):
                settled=True
                for ticket in sorted(folder.glob("ready-*.json")):
                    try:
                        row=finalize(folder,ticket,history)
                        result["recovered"]+=row["inserted"]
                        result["skipped"]+=row["skipped"]
                    except Pending:
                        result["pending"]+=1
                        settled=False
                    except Exception:
                        result["failed"]+=1
                        settled=False
                if settled:
                    files.publish(folder/"complete144.json",dict(recovered=True))
        except RuntimeError:
            result["active"]+=1
        except Exception:
            result["failed"]+=1
    return result
