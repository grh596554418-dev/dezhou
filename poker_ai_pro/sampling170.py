"""Bounded all-in review for synthetic training, never used to cap a frequency.

A short IID pilot selects a new, grouped solve on the same public prefix.
Its draws are not pooled with the final solve or treated as a confidence test.
The desktop uses the single-stream schedule in adaptive97 and risk100.
"""
from . import base73
from .paired71 import BATCH, LOOKS
from .sampling76 import GROUP, training_budget

MIN_PILOT = 24
NEAR_BB = .5


def screen(view, rows, lead):
    jam = next((r for r in rows if r["action"] == "ALL_IN"), None)
    if jam is None:
        return "no_jam", {}
    cap = max((view.committed[s-1] + view.stacks[s-1]
               for s in view.active if s != view.seat), default=0)
    matchable = max(0, min(jam["target"],cap)-view.high)
    gap = (lead["total_ev"]-jam["total_ev"])/view.bb
    evidence = dict(increase=matchable, gap_bb=gap, near_bb=NEAR_BB)
    if not matchable:
        return "passive", evidence
    if lead["action"] == "ALL_IN":
        return "jam_lead", evidence
    return ("jam_close" if abs(gap) <= NEAR_BB else "ordinary"), evidence


def _contrast(result, jam, other):
    """Use the two actual actions, even when a third action is the EV leader."""
    risk = result["baseline"]["sampling_risk"]
    moves = {(r["action"],0 if r["action"]=="FOLD" else r["target"]):i
             for i,r in enumerate(result["actions"])}
    j,k = moves[jam],moves[other]
    a,b = (risk["plan_indices"][i] for i in (j,k))
    pair, = (p for p in result["paired71"]["pairs"] if (p["i"],p["j"])==(min(a,b),max(a,b)))
    lo,hi = (pair["low"],pair["high"]) if a<b else (-pair["high"],-pair["low"])
    return dict(jam_ev=result["actions"][j]["total_ev"],other_ev=result["actions"][k]["total_ev"],
                low=lo,high=hi,overlap=lo<=0<=hi),risk["deep_prices"][j]


def _confirm(view, pilot, current, result):
    """One final look for a contested, positive-value choice at low exposure."""
    if (pilot[0]=="ALL_IN") == (current[0]=="ALL_IN"):
        return None
    jam,other = (pilot,current) if pilot[0]=="ALL_IN" else (current,pilot)
    contrast,price = _contrast(result,jam,other)
    pot = price["pot"] + view.due
    # Reuse the 40 BB exposure boundary. A large pot alone must not turn
    # a deep-stack confrontation into a shallow one.
    if (not 0 < price["effective_increase"] < 40*view.bb or
            price["effective_increase"] > 2*pot or not contrast["overlap"] or
            min(contrast["jam_ev"],contrast["other_ev"])<=0):
        return None
    return dict(triggered=True,reason="shallow_positive_overlap",before=list(current),
                jam=list(jam),other=list(other),first=contrast,verified_at=BATCH,
                increase=price["effective_increase"],pot_after_call=pot)


def review(view, record, options, verify, *, resample=True, confirm=True):
    """Require the caller's complete verification and legal lead at each look."""
    if type(resample) is not bool or type(confirm) is not bool:
        raise ValueError("Expected a boolean resampling mode")

    retries = []
    def solve(params):
        from . import trace251
        original = params["seed"]
        for attempt in range(3):
            try:
                with training_budget():
                    result = base73.run(record, **params)
                break
            except ValueError as exc:
                if str(exc)!="Joint range sampling budget exceeded":
                    raise
                failure = dict(seed=params["seed"],error=str(exc),samples=params.get("samples"))
                retries.append(failure)
                trace251.retry257(failure)
                if attempt==2:
                    raise
                # Resample hidden ranges only, with the identical public decision and budget.
                params = dict(params,seed=int(base73.digest(["retry257",original,attempt])[:15],16))
        decision, action = verify(result)
        base = result["baseline"]
        if base.get("method") != "conditional_enumeration":
            if (base.get("seed") != params["seed"] or
                    "samples" in params and result["samples"] != params["samples"]):
                raise ValueError("Training solver did not honor seed or budget")
        if attempt:
            retries[-1]["successful_seed"] = params["seed"]
        return result,decision,action

    q,decision,action = solve(options)
    pilot = q["samples"]
    requested = options.get("samples")
    if not pilot:
        reason, evidence = "exact", {}
    elif requested is None:
        reason, evidence = "adaptive97", {}
    elif not resample:
        reason, evidence = "fixed_replay", {}
    elif pilot < MIN_PILOT:
        reason, evidence = "smoke_only", {}
    elif pilot >= BATCH:
        reason, evidence = "fixed_budget", {}
    else:
        reason, evidence = screen(view, q["actions"], decision["actions"][0])
    trigger = reason in ("jam_lead","jam_close")
    audit = dict(requested=requested, pilot=pilot, before=list(action), reason=reason,
                 triggered=trigger, pilot_verified=True, **evidence)
    def grouped(n):
        params = dict(options, samples=n, refine=False, sampling_risk=True)
        result, verified, move = solve(params)
        paired = result.get("paired71") or {}
        if (result["samples"] != n or paired.get("groups") != n//GROUP or
                not result["baseline"].get("sampling_risk")):
            raise ValueError("Grouped training review missing")
        return result, verified, move

    draws = pilot
    if trigger:
        # Keep sizing, experiment and seed intact. This is a fresh grouped draw
        # stream, not an extension of the pilot and not a vote across two solves.
        first = tuple(action)
        q,decision,action = grouped(BATCH)
        draws += BATCH
        follow = _confirm(view,first,tuple(action),q) if confirm else None
        if follow:
            # Same grouped prefix as the 400-draw solve. The 1200 solve
            # supersedes it, so count CPU work but never pool repeated draws.
            q,decision,action = grouped(BATCH*LOOKS)
            draws += q["samples"]
            last,_ = _contrast(q,tuple(follow["jam"]),tuple(follow["other"]))
            follow.update(after=list(action),samples=q["samples"],last=last,
                          overlap=last["overlap"],changed=follow["before"]!=list(action),
                          repeated_prefix=BATCH)
            audit["confirm174"] = follow
    audit.update(after=list(action), changed=list(action)!=audit["before"],
                 final=q["samples"], draws=draws,
                 grouped_stress=bool(q["baseline"].get("sampling_risk")))
    if retries:
        audit.update(retries257=retries,final_seed257=q["baseline"].get("seed"))
    return q, decision, action, audit
