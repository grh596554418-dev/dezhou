"""Use the verified panel engine as an offline self-play policy.

Each invocation consumes just the seat's immutable decision view. No deal,
future board, other hole cards, realized rewards or opponent recipes enter the
solver. The caller supplies a separate Monte Carlo seed and the round holders.
"""
from dataclasses import asdict

from . import base73
from .effective75 import contestable
from .hand112 import View, _decision
from . import trace251
from time import perf_counter_ns
from .offline_review import unified69
from .sampling76 import GROUP
from .sampling170 import review
from .paired71 import BATCH
from .seat_rules import CLOCKWISE_SEATS, blind_seats, positions_by_seat
from .table111 import SEATS

# Public recipes are serializable. Solver parameters are bound locally by name.
_GRID = (("baseline",None),("narrow",(1,3)),("wide",(5,4)))
RECIPES = dict(_GRID)


class EngineError(RuntimeError):
    """No certified action. Abort this simulation instead of substituting a bot."""


def expand_root(plan,rule,initial,hero,pot,recipe):
    """Add one legal size before drawing. No changes to continuation policies."""
    numerator,denominator = dict(_GRID)[recipe]
    targets = list(plan.get("targets",()))
    audit = dict(recipe=recipe,fraction=[numerator,denominator],original=targets,added=None)
    if rule is None:
        return dict(plan,sizing121=dict(audit,reason="no_full_increase"))
    high = initial["high"]
    commits,stacks = initial["committed"],initial["remaining"]
    cap = min(rule["max_amount"],max(commits[s]+stacks[s]
                                    for s in initial["active"] if s!=hero))
    lo,step = rule["min_amount"],rule["step"]
    price = pot+high-commits[hero]
    audit.update(high=high,minimum=lo,cap=cap,pot_after_call=price)
    if cap<lo:
        return dict(plan,sizing121=dict(audit,reason="unmatchable"))
    # Round to the closest step (ties upward), bounded by the deepest caller.
    offset = (high-lo)*denominator+price*numerator
    steps = (2*offset+step*denominator)//(2*step*denominator)
    candidate = lo+step*max(0,min((cap-lo)//step,steps))
    if candidate in targets or candidate==commits[hero]+stacks[hero]:
        return dict(plan,sizing121=dict(audit,reason="already_available"))
    audit.update(added=candidate,reason="added")
    return dict(plan,targets=sorted([*targets,candidate]),sizing121=audit)


def _holders(values):
    if values is None:
        return None
    seats = tuple(values)
    if (len(seats)>7 or len(set(seats))!=len(seats)
            or any(type(s) is not int or s not in SEATS for s in seats)):
        raise ValueError("Expected unique holders of an open nine-seat round")
    return tuple(sorted(seats))


def snapshot(view,holders=None, *, dynamic=None):
    """Rebuild a DEMO input from public debits plus each current stack.

    A street with a refund closed the action for all opponents, so it cannot
    precede a further decision. Only the current seat's hand is represented.
    """
    if not isinstance(view,View):
        raise ValueError("Expected hand112.View")
    holders = _holders(holders)
    if dynamic is not None and holders is not None:
        raise ValueError("Two incompatible accounting modes")
    dealt = SEATS if dynamic is None else tuple(sorted(dynamic[1]))
    v = view
    sb,bb = blind_seats(v.button,dealt)
    if (v.bb not in (4,6) or 2*v.ante!=v.bb or v.seat not in dealt
            or v.position!=positions_by_seat(v.button,dealt)[v.seat]
            or len(v.stacks)!=9 or len(v.committed)!=9
            or v.high!=max(v.committed) or v.stack!=v.stacks[v.seat-1]
            or v.ceiling!=v.stack+v.committed[v.seat-1]
            or v.call!=min(v.high,v.ceiling) or v.due!=v.call-v.committed[v.seat-1]):
        raise ValueError("Decision view disagrees with seat or price")
    paid = dict.fromkeys(dealt,v.ante)
    paid[sb] += v.ante
    paid[bb] += v.bb
    active = set(dealt)
    actions,route = [],[]
    for i,e in enumerate(v.history,1):
        if e.seat not in active or e.pot!=sum(paid.values()):
            raise ValueError("Inconsistent public action history")
        row = dict(street=e.street,seat=e.seat)
        if e.paid:
            paid[e.seat] += e.paid
            row["amount"] = e.paid
            kind = "call" if e.target<=e.high else "raise" if e.high else "bet"
            actions.append(dict(row,kind="wager",semantics="incremental"))
        else:
            kind = e.kind.lower()
            if kind=="fold":
                active.remove(e.seat)
            actions.append(dict(row,kind=kind))
        route.append(dict(row,kind=kind,sequence=i,pot_before=e.pot,evidence=f"{i}:{i}:synthetic"))
    if tuple(sorted(active))!=v.active or sum(paid.values())!=v.pot:
        raise ValueError("Inconsistent roster or gross pot")
    digest = base73.digest([asdict(v),holders])
    common = dict(hand_id="sim-"+digest[:20],table_id="offline121")
    state = dict(common,revision=1,status="ready",dealer=v.button,street=v.street,
                 hero_to_act=True,actor=v.seat,hero_cards=list(v.hand),visible_cards=list(v.board),
                 pot=v.pot,contributions=list(v.committed),seats=[s in dealt for s in SEATS],stacks=list(v.stacks))
    if holders is not None:
        state.update(squid_remaining=8-len(holders),
                     squid_owners=["present" if s in holders else "absent" for s in SEATS])
    profile = dict(status="VERIFIED",source="synthetic",short_open_rule="FULL_INCREMENT",
                   variant=f"NLHE_{v.ante}_{v.bb}_{v.ante}_CUMULATIVE",fold_without_wager=False,
                   clockwise_dealt_seats=[s for s in CLOCKWISE_SEATS if s in dealt])
    replay = dict(common,state_version=1,data_class="DEMO",rules_status="VERIFIED",
                  game="classic-squid" if holders is not None or dynamic else "standard",game_type="NLHE",
                  blinds=[v.ante,v.bb],ante=v.ante,hero_seat=v.seat,source_sha256=digest,
                  frame=len(actions)+1,timestamp="2026-01-01T00:00:00+00:00",
                  small_blind=sb,big_blind=bb,position=v.position,panel_route=route,
                  actions=actions,legal_rule_profile=profile,
                  event_ids=[f"{digest}-{i}" for i in range(len(actions))],
                  stacks={str(s):v.stacks[s-1]+paid[s] for s in dealt})
    if dynamic is not None:
        from types import SimpleNamespace
        from .dynamic_ev165 import attach
        current, slots = dynamic
        state.update(evidence=f"offline167:{len(actions)+1}", squid_remaining=current.remaining,
                     squid_owners=[None if s not in slots else
                                   "present" if slots[s] in current.holders else "absent" for s in SEATS])
        packet = dict(status="verified", round=current.as_dict(), seats={str(k):v for k,v in slots.items()},
                      frame_id=state["evidence"], hand_id=state["hand_id"], capture_ns=len(actions)+1,
                      revision=state["revision"], detail="offline167")
        attach(SimpleNamespace(**state), replay, packet)
    return dict(input_snapshot=dict(state=state,replay=replay))


def _solve(view,holders,recipe,options,entry, *, resample):
    record = snapshot(view,holders)
    raw = record["input_snapshot"]
    start = raw["replay"]["stacks"]
    wagers = {s:start[str(s)]-view.stacks[s-1]-view.ante for s in SEATS}
    pot = 9*view.ante+contestable(wagers,wagers[view.seat]+view.due) if view.due else view.pot
    entry.update(input_snapshot=raw,input_sha256=base73.digest(raw),seat=view.seat,street=view.street,
                 position=view.position,button=view.button,bb=view.bb,holders=holders,
                 decision_index=len(view.history),pot=view.pot,due=view.due,contestable=pot,
                 pot_odds=view.due/(pot+view.due),minimum=view.minimum,ceiling=view.ceiling)

    def verified(q):
        base = q["baseline"]
        # Same verification, reconciliation and ranking used to display a suggestion.
        decision = unified69.estimate(q,lambda _: "",require_verified=True,snapshot=raw)
        check = decision.get("verify81") or {}
        entry["verification"] = check.get("status","missing")
        if (decision["status"]!="ready" or entry["verification"]!="verified"
                or base.get("level")!="B" or base.get("input_sha256")!=entry["input_sha256"]
                or not decision.get("actions")):
            raise EngineError(f"Panel rejected decision: {decision['status']} / {check.get('reason')}")
        lead = decision["actions"][0]
        kind = lead["action"]
        target = 0 if kind=="FOLD" else lead["target"]
        action = _decision(view,(kind,target))
        size = (base.get("plan") or {}).get("sizing121")
        if recipe!="baseline" and base["method"]!="conditional_enumeration":
            if (not size or size.get("recipe")!=recipe or
                    (size["added"] is not None and not any(
                        r["target"]==size["added"] and r["action"] in ("BET","RAISE") for r in q["actions"]))):
                raise EngineError("Configured root size missing from verified candidates")
        return decision, action

    q, decision, action, review_log = review(view, record, options, verified, resample=resample)
    base = q["baseline"]
    entry.update(samples=q.get("samples"),method=base.get("method"),level=base.get("level"),
                 sampling170=review_log)
    if review_log["triggered"]:
        entry["precision"] = "jam_review"
    lead = decision["actions"][0]
    kind, target = action
    size = (base.get("plan") or {}).get("sizing121")
    if "experiment" in entry:
        entry["experiment_adjustments"] = sum(r.get("trace",{}).get("experiment127_adjustments",0)
                                               for r in q["actions"])
    pairing = q.get("paired71") or {}
    adaptive = pairing.get("adaptive97") or {}
    keys = ("action","target","total_ev","chip_ev","squid_ev","stress_min","policy_weight","mc95")
    entry.update(status="ready",action=kind,target=target,total_ev=lead["total_ev"],
                 selection_basis=trace251.basis(base.get("method")),
                 confidence=decision.get("confidence"),sampling_overlap=decision.get("sampling_overlap"),
                 scenario_sensitive=decision.get("scenario_sensitive"),sizing121=size,
                 groups=pairing.get("groups"),stop=pairing.get("reason"),risk100=adaptive.get("risk100"),
                 enumerated_combos=q.get("enumeration",{}).get("enumerated_combos"),
                 stability110=decision.get("ev95",{}).get("stability110"),
                 jam173=decision.get("ev95",{}).get("jam173"),
                 actions=[{k:r[k] for k in keys if k in r} for r in q["actions"]])
    return action


def policy(*,recipe="baseline",holders=None,samples=400,seed=121,log=None,experiment=None,resample=True,
           styles251=None):
    """None uses panel precision. Set resample=False to replay an old fixed experiment."""
    group = _holders(holders)
    if (type(resample) is not bool or type(recipe) is not str or recipe not in dict(_GRID) or type(seed) is not int or
            samples is not None and (type(samples) is not int or not 1<=samples<=30000)
            or log is not None and not isinstance(log,list)):
        raise ValueError("Invalid engine recipe, seed, log or sample count")
    from .jam127 import settings
    config = settings(experiment)
    if recipe!="baseline" and config:
        raise ValueError("Use baseline for joint experiments")
    options = dict(seed=seed)
    if samples is not None:
        options.update(refine=False,samples=samples,sampling_risk=samples>=BATCH and samples%GROUP==0)
    if recipe!="baseline":
        options["root_size121"] = recipe

    def choose(view):
        started = perf_counter_ns()
        entry = dict(recipe=recipe,seed=seed,requested_samples=samples,
                     precision="adaptive" if samples is None else "fixed")
        try:
            entry.update(trace251.facts(view,styles251))
            current = dict(options)
            selected = recipe
            if config:
                entry["experiment"] = config.copy()
                current["simulation127"] = config.copy()
                if view.street=="preflop" and config.get("preflop"):
                    from .entry129 import select_size
                    selected = select_size(config)
                elif view.street!="preflop" and (config.get("postflop") or config.get("river")):
                    from .river130 import select_size
                    selected = select_size(config,view.street)
                if selected!="baseline":
                    current["root_size121"]=selected
            return _solve(view,group,selected,current,entry,resample=resample)
        except Exception as error:
            entry.update(status="blocked",reason=str(error),failure_type=type(error).__name__)
            raise EngineError(f"Engine simulation stopped: {error}") from error
        finally:
            trace251.elapsed(entry,started)
            if log is not None:
                log.append(entry)
    return choose
