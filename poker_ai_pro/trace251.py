"""Offline decision evidence. Wall time and unsuccessful attempts stay outside replay hashes."""
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from time import perf_counter_ns
from uuid import uuid4

from . import batch115

_attempt = ContextVar("training_attempt251",default=None)


def facts(view,styles):
    """Describe legal targets separately from the finite set whose EV was solved."""
    from .evidence251 import menu
    return dict(seat=view.seat,street=view.street,seq=len(view.history)+1,
                seat_seq=1+sum(e.seat==view.seat for e in view.history),
                opponents={str(s):v for s,v in (styles or {}).items() if s!=view.seat},
                legal_targets=menu(view))


def basis(method):
    return (["policy_weight","stress_min","total_ev","prefer_check_on_tie"]
            if method=="restricted_maximin" else ["total_ev","prefer_check_on_tie"])


@contextmanager
def attempt(path,identity):
    """One separately checksummed event per attempted checkpoint, never per cache hit."""
    if path is None or path.exists():
        yield
        return
    rows = []
    token = _attempt.set(rows)
    started = perf_counter_ns()
    status,error = "committed",None
    try:
        yield
    except BaseException as exc:
        cause = exc.__cause__ or exc
        status = "timeout" if isinstance(cause,TimeoutError) else (
            "interrupted" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else "failed")
        error = dict(kind=type(cause).__name__,message=str(cause))
        if isinstance(exc,(ValueError,ArithmeticError,RuntimeError,TypeError,KeyError,IndexError)):
            # Only a new, unpublished hand can be isolated. Never swallow a
            # corrupt checkpoint, a cancellation, or an I/O failure.
            exc.failed_hand257 = True
        raise
    finally:
        _attempt.reset(token)
        elapsed = perf_counter_ns()-started
        folder = path.parent/"attempts251"
        folder.mkdir(exist_ok=True)
        batch115.publish(folder/f"{path.stem}-{uuid4().hex}.json",
                         dict(schema=251,checkpoint=path.name,identity=identity,status=status,error=error,
                              elapsed_ns=elapsed,decisions=rows))


def retry257(failure):
    rows = _attempt.get()
    if rows is not None:
        rows.append(dict(failure,status="sampling_failed"))


def elapsed(entry,started):
    from .resource257 import checkpoint
    duration=perf_counter_ns()-started
    checkpoint(entry.get("status")=="ready" and entry.get("verification")=="verified")
    rows = _attempt.get()
    if rows is None:
        return
    row = {k:entry.get(k) for k in ("seq","seat_seq","street","seat","seed","input_sha256",
                                     "status","verification","samples","hand_seed")}
    row["elapsed_ns"] = duration
    if entry.get("status")!="ready":
        row["incomplete"] = entry.copy()
    rows.append(row)


def verify(game):
    """Replay the hand and bind each solver entry to its own public action prefix."""
    from . import evidence251, base73
    from .offline_review.unified69 import ranked
    if not isinstance(game,dict):
        return dict(status="incomplete",reason="missing game")
    hand = game.get("evidence251")
    result = evidence251.verify(hand)
    if result["status"]!="verified":
        return result
    try:
        log = next(game[k] for k in ("log","decisions","engine") if k in game)
        seat = game["engine_seat251"]
        steps = [step for step in hand["actions"] if step["seat"]==seat]
        if not isinstance(log,list) or len(log)!=len(steps):
            return dict(status="incomplete",reason="decision count mismatch")
        for note,step in zip(log,steps):
            raw = note["input_snapshot"]
            state = raw["state"]
            before = step["before"]
            options = note["actions"] if "actions" in note else note["options"]
            method = note["method"]
            if (not options or note["status"]!="ready" or note["verification"]!="verified"
                    or note["selection_basis"]!=basis(method) or note["input_sha256"]!=base73.digest(raw)
                    or any(step[k]!=note[k] for k in ("seq","seat_seq","street","seat"))
                    or note["legal_targets"]!=before["menu"] or state["actor"]!=seat
                    or state["street"]!=step["street"] or len(raw["replay"]["panel_route"])!=step["seq"]-1
                    or any(state[k]!=before[v] for k,v in (("hero_cards","hand"),("visible_cards","board"),
                           ("stacks","stacks"),("pot","pot"),("contributions","committed")))
                    or set(note["opponents"])!={str(s) for s in hand["seats"] if s!=seat}
                    or note["samples"]!=note["sampling170"]["final"] or "confidence" not in note):
                raise ValueError("decision evidence mismatch")
            for candidate in options:
                low,high = before["menu"][candidate["action"]]
                # The EV branch retains money already paid. The game command
                # encodes FOLD with zero additional spend and a zero target.
                if candidate["action"]=="FOLD":
                    low = high = before["paid"]
                if (not low<=candidate["target"]<=high
                        or not all(isfinite(candidate[k]) for k in ("total_ev","chip_ev","squid_ev"))):
                    raise ValueError("invalid candidate")
            lead = ranked(dict(actions=options,baseline=dict(method=method)))[1][0]
            chosen = (note["action"],note["target"]) if "action" in note else tuple(note["move"])
            if chosen!=(step["kind"],step["target"]) or chosen!=(lead["action"],0 if lead["action"]=="FOLD" else lead["target"]):
                raise ValueError("decision does not match recorded move")
        return dict(result,decisions=len(log))
    except (KeyError,IndexError,StopIteration):
        return dict(status="incomplete",reason="missing decision facts")
    except (ValueError,TypeError,ArithmeticError,AttributeError):
        return dict(status="invalid",reason="inconsistent decision evidence")
