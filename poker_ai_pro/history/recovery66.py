"""Read-only projection of reviewed legacy hands. Never infer a physical seat."""
import json
import re
from ..seat_rules import PREFLOP_POSITIONS

# Only administrator-confirmed raw spelling corrections relevant to this archive.
_ALIASES = {"咕咕鸡鸡哒":"咕咕鸡鸡咕","缇里咖啡金":"提里咖啡好","混沌69":"混炸69","水哥":"肥了个大马"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def recover(hand, roster, events):
    """Return projected rows and evidence. Only for the separately audited legacy corpus."""
    try:
        return _project(dict(hand), sorted(map(dict,roster),key=lambda r:r["ordinal"]), list(map(dict,events)))
    except (KeyError, TypeError, AttributeError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError("invalid_legacy_evidence") from exc


def _project(h, rs, es):
    raw=json.loads(h["raw_json"])
    info=raw["hand"]
    key=h["external_key"]
    _require(h["review_status"]=="verified" and h["button_seat"] is None and
             (h["sb"],h["bb"],h["mode"])==(3,6,"classic_squid") and
             (info["small_blind"],info["big_blind"],info["squid_game"],info["hand_id"])==(3,6,1,key),
             "outside_legacy_scope")
    n=len(rs)
    _require(n in (7,8,9) and n==len(raw["players"])==len(raw["hand_players"]) and
             len({r["player_id"] for r in rs})==n,"roster_conflict")
    for i,(r,p,m) in enumerate(zip(rs,raw["players"],raw["hand_players"]),1):
        _require(r["hand_id"]==h["id"] and r["ordinal"]==i and r["dealt"] is None and
                 r["seat"] is None and r["position"]==m["position"] and r["player_id"] is not None and
                 r["observed_name"]==p["display_name"] and p["player_id"]==m["player_id"] and
                 m["hand_id"]==key,"roster_conflict")
    actions=raw["actions"]
    _require(2+n<=len(es)<=2+3*n and sum(x["street"]=="preflop" for x in actions)==len(es),
             "incomplete_preflop")
    for seq,e in enumerate(es,1):
        a=actions[seq-1]
        actor=e["roster_ordinal"]
        _require(e["hand_id"]==h["id"] and e["seq"]==a["record_order"]==seq and
                 e["kind"]==a["action"]==a["original_action"] and a["hand_id"]==key and
                 e["street"]==a["street"]=="preflop" and e["provenance"]=="imported" and
                 a["is_inferred"]==0 and json.loads(e["raw_json"])==a and
                 e["amount"] is None and e["amount_semantics"] is None and
                 e["raw_amount"]==json.dumps(a["amount"]),"raw_event_conflict")
        _require(type(actor) is int and 1<=actor<=n and
                 raw["players"][actor-1]["player_id"]==a["player_id"] and
                 _ALIASES.get(a["raw_name"],a["raw_name"])==rs[actor-1]["observed_name"],
                 "actor_conflict")
        e["amount"]=a["amount"]
        _require(a["amount"] is None or type(a["amount"]) is int,"non_integer")
    _require([(e["kind"],e["amount"]) for e in es[:2]]==[("blind",3),("blind",6)] and
             not any(e["kind"]=="blind" for e in es[2:]),"nonstandard_blinds")
    _require(all(e["kind"] in {"fold","check","call","raise"} for e in es[2:]),"unsupported_action")
    # The complete first orbit is necessary: every player must act, including both blinds.
    orbit=[e["roster_ordinal"] for e in es[2:n+2]]
    _require(len(set(orbit))==n and orbit[-2:]==[e["roster_ordinal"] for e in es[:2]],"first_orbit")
    for actor,label in zip(orbit,(*PREFLOP_POSITIONS[n],"BTN","SB","BB")):
        r=rs[actor-1]
        _require(r["position"] in (None,label) or label=="BTN" and r["position"]=="D","position_conflict")
        r.update(position=label,dealt=1)
    paid=dict.fromkeys(orbit,0)
    for e in es[:2]:
        paid[e["roster_ordinal"]]=e["amount"]
        e["amount_semantics"]="incremental"
    active=set(orbit)
    waiting=list(orbit)
    paths=[(paid,6,6,[],[])]
    notes=info.get("notes") or ""
    for e in es[2:]:
        p,k,x=e["roster_ordinal"],e["kind"],e["amount"]
        _require(len(active)>=2 and waiting and waiting.pop(0)==p,"action_order")
        if k=="fold":
            active.remove(p)
        if k=="raise":
            idx=orbit.index(p)
            waiting=[s for s in orbit[idx+1:]+orbit[:idx] if s in active]
        choices=[]
        for paid,high,last,amounts,proof in paths:
            prior=paid[p]
            if k=="raise" and x and x>0:
                # Treat numbers as targets or increments until a later call disambiguates.
                targets={x,x+prior}
                expression=r"加(?:注)?到\s*"+str(x)+r"(?![\d.])"
                match=re.search(expression,re.split("翻牌|转牌|河牌",notes,1)[0])
                if prior and match:
                    targets={x}
                    proof=proof+[(e["seq"],match.group())]
                for target in targets:
                    if target-high>=last:
                        choices.append(({**paid,p:target},target,target-high,amounts+[target],proof))
            elif k=="call" and high>prior and x in (high,high-prior):
                choices.append(({**paid,p:high},high,last,amounts+[high-prior],proof))
            elif x in (0,None) and (k=="fold" or k=="check" and prior==high):
                choices.append((paid,high,last,amounts+[0],proof))
        paths=choices
        _require(paths,"wager_conflict")
    _require(not waiting or len(active)==1,"preflop_not_closed")
    # A bare "flop X" may describe a wager. Only use this evidence when the
    # note confirms the same pot across the next two street boundaries.
    stable=re.search(r"翻牌(?:底池)?(\d+)，转牌、河牌起始底池均\1(?!\d)",notes)
    if stable:
        paths=[(w,high,last,am,proof+[(None,stable.group())])
               for w,high,last,am,proof in paths if 3*n+sum(w.values())==int(stable[1])]
        _require(paths,"street_pot_conflict")
    _require(len(paths)==1,"ambiguous_raise")
    paid,_,_,amounts,proof=paths[0]
    for e,value in zip(es[2:],amounts):
        e.update(amount=value,amount_semantics="raise_to" if e["kind"]=="raise" else "incremental")
    return rs,es,dict(orbit=orbit,notes=proof,paid=paid,preflop_gross=3*n+sum(paid.values()))
