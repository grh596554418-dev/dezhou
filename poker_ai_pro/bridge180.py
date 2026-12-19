"""Close a short, single-field money occlusion with independent bookends.

This only proposes a row for the archive's strict, ordered action replay.
Never alter the recorded observation, fund a live advice or infer a missing seat.
"""
from .archive93 import _chips, _need

MAX_INTERVAL_NS = 900_000_000
MAX_HIDDEN = 2


def propose(rows, obs, state, total, base, bets, stacks, labels, excluded):
    """Return a unique one-field solution or raise. The next raw anchor is mandatory."""
    _need(rows and _chips(base) and len(bets)==len(stacks)==9, "amount")
    left = rows[-1]
    if "bridge180" in left:
        left = rows[-1-left["bridge180"]["offset"]]
    offset = rows[-1]["frame"] + 1 - left["frame"]
    _need(1 <= offset <= MAX_HIDDEN and
          obs.capture_ns - left["capture_ns"] < MAX_INTERVAL_NS, "amount")
    _need((left["street"], left["board"], left["excluded"], left["collected"]) ==
          (state.street, tuple(state.visible_cards), excluded, base), "amount")
    fields = {"pot.total": total, **{f"seat.{i}.bet":n for i,n in enumerate(bets,1)}}
    missing = [k for k,v in fields.items() if v is None]
    _need(len(missing)==1 and all(n is None or _chips(n) for n in fields.values()), "amount")
    field = missing[0]
    raw = obs.fields.get(field)
    _need(raw is not None and raw.value is None and "conflict" not in raw.reason
          and not state.absent_contributions, "amount")
    # Infer one hidden contribution by subtraction, or a missing total by summation.
    trial = list(bets)
    if total is None:
        total = base + sum(trial)
        inferred = total
    else:
        inferred = total-base-sum(n for n in trial if n is not None)
        trial[trial.index(None)] = inferred
        candidate = obs.fields.get(field+"_candidate")
        _need(not candidate or ("conflict" not in candidate.reason and
              (candidate.value is None or _chips(candidate.value) and candidate.value==inferred)), "amount")
    trial = tuple(trial)
    _need(_chips(inferred) and (state.pot is None or state.pot==total)
          and (state.contributions is None or tuple(state.contributions)==trial), "amount")
    debit = total - left["pot"]
    changed = [i for i,(a,b) in enumerate(zip(left["contributions"],trial)) if a!=b]
    _need(len(changed)==1 and debit>0, "amount")
    i = changed[0]
    a,b = left["stack_candidates"][i], stacks[i]
    _need((_chips(a) and _chips(b) and a-b==debit==trial[i]-left["contributions"][i])
          and field in ("pot.total", f"seat.{i+1}.bet")
          and i+1 not in excluded and labels[i] in ("call","raise","bet"), "amount")
    if offset>1:
        _need(rows[-1]["contributions"]==trial and rows[-1]["stack_candidates"]==stacks
              and rows[-1]["action_labels"]==labels, "amount")
    return total, trial, dict(field=field, value=inferred, offset=offset,
                              seat=i+1, debit=debit, before=left["frame"],
                              basis="pot_and_stack_bookends")


def confirm(rows, right):
    """Require a subsequent full direct reading, before collection or another debit."""
    count = rows[-1]["bridge180"]["offset"]
    left = rows[-1-count]
    _need(0 < right["capture_ns"] - left["capture_ns"] <= MAX_INTERVAL_NS, "amount")
    for row in rows[-count:]:
        patch = row["bridge180"]
        i = patch["seat"]-1
        _need(all(right[key]==row[key] for key in (
            "street","board","excluded","pot","collected","contributions","stack_candidates"))
            and right["action_labels"][i]==row["action_labels"][i], "amount")
        patch["after"] = right["frame"]


def certify(rows, actions, dealt):
    """Attribution is legal only when a replayed money event matches the debit."""
    patches = []
    for row in rows:
        patch = row.get("bridge180")
        if not patch:
            continue
        _need("after" in patch and patch["seat"] in dealt, "amount")
        frame = patch["before"] + 1
        matches = [a for a in actions if a["frame"]==frame and a["seat"]==patch["seat"]
                   and a["kind"]==row["action_labels"][patch["seat"]-1]]
        _need(len(matches)==1, "amount")
        if patch["offset"]==1:
            matches[0]["basis"] += "+bridge180"
        patches.append(dict(frame=row["frame"], **patch))
    return patches
