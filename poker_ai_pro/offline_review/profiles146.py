"""Publish a fully loaded directory off Tk and adopt it only at a hand boundary."""
from datetime import datetime,timezone
from .identities import HistoryDirectory


def prepare(audit):
    try:
        directory=HistoryDirectory(audit.history)
    except Exception as exc:
        with audit.lock:
            audit.stats["profile_error"]=type(exc).__name__
        return
    with audit.lock:
        n=audit.stats.get("profile_revision",0)+1
        audit.stats.update(profile_revision=n,profile_error=None)
        audit.directory146=(n,directory)


def advance(panel,state):
    audit=getattr(panel,"audit141",None)
    if not audit or not state.hand_id:
        return False
    key=(audit.video.parent.name,state.table_id,state.hand_id)
    if getattr(panel,"_hand146",None)==key:
        return False
    panel._hand146=key
    if panel.g54:
        panel.g54.boundary146=(key,datetime.now(timezone.utc))
        panel.g54.reset_profiles()
    with audit.lock:
        current=getattr(audit,"directory146",None)
        if not current or current[0]==audit.stats.get("adopted_revision"):
            return False
        n,updated=current
        previous=panel.identities.directory
        if (previous.path!=updated.path or any(updated.labels.get(label)!=pid
                                               for label,pid in previous.labels.items())):
            audit.stats["profile_error"]="identity_changed"
            return False
        audit.stats["adopted_revision"]=n
    panel.identities.directory=updated
    panel.history_cache.clear()
    return True
