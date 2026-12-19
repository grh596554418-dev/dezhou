"""Exact Solver comparison for recorded decisions, independent of live lookup."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from ..p1_engine import bind_input, LegalActionEngine
from ..p1_rules import derive_limits
from ..poker_math.cards import validate_cards


def configuration(record):
    from ..state import TableState
    snapshot = record["input_snapshot"]
    state = dict(snapshot["state"])
    for name in ("visible_cards","hero_cards","seats","stacks","contributions","squid_owners"):
        if state.get(name) is not None:
            state[name] = tuple(state[name])
    replay = snapshot["replay"]
    from datetime import datetime
    streets = ("preflop","flop","turn","river")
    street_index = streets.index(state["street"])
    if len(state["visible_cards"]) != (0,3,4,5)[street_index]:
        raise ValueError("BOARD_CUT")
    for action in replay["actions"]:
        if (streets.index(action["street"]) > street_index
                or ("frame" in action and action["frame"] > replay["frame"])
                or ("timestamp" in action and datetime.fromisoformat(action["timestamp"]) > datetime.fromisoformat(replay["timestamp"]))):
            raise ValueError("FUTURE_ACTION")
    bound = bind_input(TableState(**state), replay)
    legal = LegalActionEngine().generate(bound,derive_limits(bound))
    rules = replay["legal_rule_profile"]
    ordered_actions = [{k:getattr(e,k) for k in ("street","seat","kind","amount","semantics")}
                       for e in bound.ledger.entries]
    return dict(game_type=replay["game_type"],game=replay.get("game","standard"),street=state["street"],
                board=list(state["visible_cards"]),actor=bound.hero_seat,position=bound.position,
                dealt=list(bound.ledger.dealt),active=list(bound.snapshot.active),dealer=state["dealer"],
                starting_stacks=dict(bound.snapshot.starting_stacks),remaining=dict(bound.snapshot.remaining),
                pot=bound.snapshot.pot,blinds=replay["blinds"],ante=replay["ante"],
                small_blind=replay["small_blind"],big_blind=replay["big_blind"],
                rules={key:rules.get(key) for key in ("variant","short_open_rule","fold_without_wager",
                      "rake_percent","rake_cap","squid_rules","settlement_sha256","clockwise_dealt_seats")},
                squid=dict(remaining=state.get("squid_remaining"),owners=state.get("squid_owners")),
                prefix=ordered_actions,legal=legal)


def normal(value):
    return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def load_artifact(directory, entry):
    name=entry["file"]
    if Path(name).name!=name:
        raise ValueError("Artifact must be beside the manifest")
    data=(directory/name).read_bytes()
    if sha256(data).hexdigest()!=entry["sha256"]:
        raise ValueError("Artifact digest mismatch")
    return json.loads(data)


def compare(record, manifest_path, tree_path, *, synthetic=False, approved_manifest_sha256=None, reviewed_rules=None):
    key=normal(configuration(record))
    manifest_bytes=manifest_path.read_bytes()
    manifest=json.loads(manifest_bytes)
    namespace="SYNTHETIC" if synthetic else "VERIFIED"
    if manifest.get("data_class")!=namespace:
        return dict(status="NAMESPACE_MISMATCH",recommendation=None)
    if not synthetic and sha256(manifest_bytes).hexdigest() != approved_manifest_sha256:
        return dict(status="MANIFEST_NOT_APPROVED", recommendation=None)
    if not synthetic:
        gap,target=manifest.get("actual_gap_bb"),manifest.get("target_gap_bb")
        if (manifest.get("convergence_status")!="CONVERGED"
                or not all(type(x) in (int,float) and isfinite(x) and x>=0 for x in (gap,target))
                or gap>target):
            return dict(status="CONVERGENCE_UNVERIFIED",recommendation=None)
    if reviewed_rules is not None:
        if reviewed_rules.get("game") != key["game"] or reviewed_rules.get("blinds") != key["blinds"] \
                or reviewed_rules.get("ante") != key["ante"] or not reviewed_rules.get("provenance"):
            return dict(status="RULES_MISMATCH", recommendation=None)
        for field in ("rake_percent", "rake_cap", "squid_rules", "settlement_sha256"):
            value = reviewed_rules.get(field)
            if value is None:
                continue
            observed = key["rules"][field]
            if observed is not None and observed != value:
                return dict(status="RULES_MISMATCH", recommendation=None)
            key["rules"][field] = value
    if not synthetic and any(key["rules"][field] is None for field in ("rake_percent", "rake_cap")):
        return dict(status="RULES_UNKNOWN", recommendation=None)
    for field in ("source","authorization","solver_name","solver_version","strategy_version"):
        if not isinstance(manifest.get(field),str) or not manifest[field].strip():
            return dict(status="SOURCE_UNVERIFIED",recommendation=None)
    requested_tree=json.loads(tree_path.read_bytes())
    config=load_artifact(manifest_path.parent,manifest["configuration"])
    exported=load_artifact(manifest_path.parent,manifest["result"])
    decision=config.get("decision")
    if isinstance(decision,dict) and isinstance(decision.get("board"),list):
        decision["board"][:3]=sorted(decision["board"][:3])
    key["board"][:3]=sorted(key["board"][:3])
    def canonical(obj):
        return json.dumps(obj,sort_keys=True,allow_nan=False)
    if canonical(decision)!=canonical(key) or canonical(config.get("betting_tree"))!=canonical(requested_tree):
        return dict(status="NO_EXACT_MATCH",recommendation=None)
    if not isinstance(requested_tree,dict) or not requested_tree.get("actions") or not requested_tree.get("tree"):
        raise ValueError("A complete explicit betting tree and candidate actions are required")
    if manifest.get("unit")!="chips":
        return dict(status="UNIT_UNKNOWN",recommendation=None)
    scope=manifest.get("value_scope")
    if scope not in {"CHIP_ONLY","CLASSIC_SQUID_FULL"}:
        return dict(status="SETTLEMENT_UNKNOWN",recommendation=None)
    if scope=="CLASSIC_SQUID_FULL" and (key["game"]!="classic-squid" or not key["rules"]["settlement_sha256"]
            or key["squid"]["remaining"] is None or len(key["squid"]["owners"] or [])!=9
            or set(key["squid"]["owners"])-{"present","absent"}):
        return dict(status="SETTLEMENT_UNKNOWN",recommendation=None)
    allowed={f"{r['action_type']}:{a}" for r in key["legal"] for a in
             (x for x in requested_tree["actions"].get(r["action_type"],[])
              if type(x) is int and r["min_amount"]<=x<=r["max_amount"])}
    expected={f"{kind}:{a}" for kind,sizes in requested_tree["actions"].items() for a in sizes}
    if allowed!=expected:
        raise ValueError("Betting tree contains illegal decision actions")
    if not allowed or (not synthetic and {a.split(":")[0] for a in allowed}!={a["action_type"] for a in key["legal"]}):
        return dict(status="INCOMPLETE_ACTIONS",recommendation=None)
    combos={}
    board=set(key["board"])
    for row in exported["combos"]:
        cards=tuple(sorted(validate_cards(row["cards"])))
        frequencies=row["frequencies"]
        if (len(cards)!=2 or board.intersection(cards) or cards in combos or set(frequencies)!=allowed
                or any(type(v) not in (int,float) or not isfinite(v) or not 0<=v<=1 for v in frequencies.values())
                or abs(sum(frequencies.values())-1)>1e-8):
            raise ValueError("Invalid combo export")
        ev=row.get("ev")
        if ev is not None and (not isinstance(ev,dict) or set(ev)-allowed or
                any(v is not None and (type(v) not in (int,float) or not isfinite(v)) for v in ev.values())):
            raise ValueError("Invalid EV export")
        combos[cards]=dict(frequencies=frequencies,ev=ev)
    hero=tuple(sorted(record["input_snapshot"]["state"]["hero_cards"]))
    selected=combos.get(hero)
    if selected is None:
        return dict(status="COMBO_MISSING",recommendation=None)
    if not synthetic and any(not row["ev"] or any(row["ev"].get(a) is None for a in allowed) for row in combos.values()):
        return dict(status="RANGE_ONLY",recommendation=None,value_scope=scope,
                    combos=[dict(cards=list(cards),frequencies=row["frequencies"]) for cards,row in combos.items()])
    return dict(status="SYNTHETIC_MATCH" if synthetic else "VERIFIED_OFFLINE_MATCH",
                recommendation=None,value_scope=scope,unit="chips",hero=selected,
                reviewed_rules=reviewed_rules,
                combos=[dict(cards=list(cards),**row) for cards,row in combos.items()],
                provenance={k:manifest[k] for k in ("source","authorization","solver_name","solver_version",
                            "strategy_version","configuration","result")})
