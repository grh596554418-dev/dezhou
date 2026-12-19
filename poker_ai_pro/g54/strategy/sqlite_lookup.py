"""Read the existing offline StrategyPackage V2 SQLite format during replay."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import sqlite3
from time import perf_counter_ns

from . import RANKS, hand_class
from ..poker_math.squid_round import RULE_ID, SEATS, observed_round

KEY_FIELDS = ("game_variant", "street", "player_count", "positions", "position",
              "stacks", "blinds", "antes", "rake_percent", "rake_cap",
              "betting_tree", "action_history", "node_path", "solver_name",
              "solver_version", "strategy_version", "data_class")
HAND_CLASSES = {r+r for r in RANKS} | {
    first+second+suffix for i, first in enumerate(RANKS)
    for second in RANKS[i+1:] for suffix in "so"
}


class StrategyNotFound(ValueError):
    """No exact, authorized strategy node."""


class StrategyIntegrityError(ValueError):
    """A strategy row failed its read-time integrity checks."""


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return sha256(value).hexdigest()


_MAX_CACHED_ROW_BYTES = 2 * 1024 * 1024


class SQLiteStrategyLookup:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self._verified_row = None

    def query(self, key, cards, *, check=lambda: None, metrics=None):
        """Query a precise key without opening SQLite for writes."""
        if set(key) != set(KEY_FIELDS) or any(key[k] is None for k in KEY_FIELDS):
            raise StrategyNotFound("Incomplete exact strategy key")
        encoded = encode(key)
        key_hash = digest(encoded)
        check()
        started = perf_counter_ns()
        with closing(sqlite3.connect(self.path.as_uri()+"?mode=ro", uri=True, timeout=0.1)) as db:
            def progress():
                try:
                    check()
                except ValueError:
                    return 1
                return 0
            db.set_progress_handler(progress, 1000)
            try:
                if metrics is not None:
                    metrics["strategy_sql_queries"] = metrics.get("strategy_sql_queries", 0) + 1
                row = db.execute(
                    "SELECT key_json, package, package_hash, raw, config, conversion_log "
                    "FROM nodes WHERE key_hash=?", (key_hash,)).fetchone()
            except sqlite3.OperationalError:
                check()
                raise
        if metrics is not None:
            metrics["sqlite_ms"] = (perf_counter_ns()-started)/1e6
        check()
        if row is None:
            raise StrategyNotFound("No row for exact game, version, and node")
        started = perf_counter_ns()
        cached = self._verified_row
        hit = cached is not None and cached[0] == encoded and cached[1] == row
        if hit:
            package, package_hash = cached[2:]
            output = deepcopy(_strategy_result(package, package_hash, key_hash, cards))
        else:
            package, package_hash = _verified_package(row, encoded)
            check()
            output = _strategy_result(package, package_hash, key_hash, cards)
            if sum(map(len, row)) <= _MAX_CACHED_ROW_BYTES:
                # Retain only an already verified exact row. Returned matrices are independent.
                self._verified_row = (encoded, row, package, package_hash)
                output = deepcopy(output)
        if metrics is not None:
            metrics["strategy_cache_hit"] = int(hit)
            metrics["strategy_decode_verify_ms"] = (perf_counter_ns()-started)/1e6
        check()
        return output

    def for_decision(self, bound, legal_actions, *, check, metrics):
        key, context = _decision_key(bound)
        result = self.query(key, bound.state.hero_cards, check=check, metrics=metrics)
        if result["config_sha256"] != context.get("config_sha256"):
            raise StrategyNotFound("Exact stored source configuration is not bound to the reviewed context")
        if result["action_order"] != context.get("action_order"):
            raise StrategyNotFound("Exact node action menu differs from reviewed context")
        legal = {item["action_id"]:item for item in legal_actions}
        for action in result["action_order"]:
            limit = legal.get(action["kind"].upper().replace("-", "_"))
            amount = action["street_total_chips"]
            if (not limit or not limit["min_amount"] <= amount <= limit["max_amount"]
                    or (amount-limit["min_amount"]) % limit["step"]):
                raise StrategyNotFound("Stored strategy action is outside the verified legal domain")
        remaining = dict(bound.snapshot.remaining)
        result["effective_stack"] = {str(seat): min(remaining[bound.hero_seat], remaining[seat])
                                     for seat in bound.snapshot.active if seat != bound.hero_seat}
        result["effective_stack_basis"] = "remaining stacks at the bound decision"
        result["squid_rules"] = context["squid_rules"]
        result["rule_source"] = context["source"]
        result["computation_status"] = "INCOMPLETE"
        return result


def _verified_package(row, encoded):
    saved_key, body, checksum, raw, config, log = row
    if saved_key != encoded or digest(body) != checksum:
        raise StrategyIntegrityError("Stored strategy key or package checksum mismatch")
    try:
        package = json.loads(body)
        if (encode({k:package[k] for k in KEY_FIELDS}) != encoded
                or digest(raw) != package["source_file_hash"]
                or digest(config) != package["artifacts"]["raw_config_sha256"]
                or digest(log) != package["artifacts"]["conversion_log_sha256"]):
            raise StrategyIntegrityError("Stored source artifact or embedded key mismatch")
        model, namespace = package["model_label"], package["data_class"]
        if (namespace not in ("DEMO", "RESEARCH", "VERIFIED")
                or namespace == "VERIFIED" and model not in ("EXACT_SOLVER", "APPROX_SOLVER")):
            raise StrategyIntegrityError("Solver model is unauthorized for the package namespace")
        rows = package["action_frequencies"]
        actions = package["action_ids"]
        order = package["action_order"]
        hands = package["hand_classes"]
        if (package["schema_version"] != 2 or package["action_frequency_layout"] != "HAND_MAJOR"
                or len(hands) != 169 or set(hands) != HAND_CLASSES or len(rows) != 169
                or not actions or len(set(actions)) != len(actions)
                or actions != [item["action_id"] for item in order]
                or any(type(item["street_total_chips"]) is not int or item["street_total_chips"] < 0 for item in order)
                or package["matrix_dimensions"] != {"hands":169,"actions":len(actions)}
                or any(len(row) != len(actions) or
                       any(type(v) not in (int,float) or not 0 <= v <= 1 for v in row)
                       or not isclose(sum(row), 1, rel_tol=0, abs_tol=2e-7) for row in rows)):
            raise StrategyIntegrityError("Invalid V2 hand-major strategy matrix")
        ev = package["per_hand_ev"]
        if (ev is not None) != (package["ev_status"] == "AVAILABLE"):
            raise StrategyIntegrityError("Inconsistent stored EV status")
        if ev is not None and (len(ev) != 169 or not all(package.get(k) for k in ("ev_unit","ev_basis","ev_scope"))
                               or any(len(row) != len(actions) or
                                      any(type(v) not in (int,float) or not isfinite(v) for v in row)
                                      for row in ev)):
            raise StrategyIntegrityError("Invalid stored diagnostic EV")
    except (KeyError, TypeError, OverflowError, json.JSONDecodeError) as exc:
        raise StrategyIntegrityError("Cannot decode stored strategy package") from exc
    return package, checksum


def _strategy_result(package, package_hash, key_hash, cards):
    namespace = package["data_class"]
    model = package["model_label"]
    hand = hand_class(cards)
    index = package["hand_classes"].index(hand)
    frequencies = package["action_frequencies"]
    return {
        "lookup_status":"EXACT_MATCH", "strategy_id":key_hash,
        "strategy_version":package["strategy_version"],
        "solver_source":package["solver_name"], "solver_version":package["solver_version"],
        "source_type":namespace, "strategy_status":namespace, "strategy_quality":model,
        "source_hash":package["source_file_hash"], "package_hash":package_hash,
        "config_sha256":package["artifacts"]["raw_config_sha256"],
        "player_count":package["player_count"], "position":package["position"],
        "starting_stacks":package["stacks"], "ante":package["antes"],
        "action_history":package["action_history"], "node_path":package["node_path"],
        "action_order":package["action_order"], "hand_class":hand,
        "action_frequencies":dict(zip(package["action_ids"], frequencies[index], strict=True)),
        "strategy_matrix":{"hand_classes":package["hand_classes"], "action_ids":package["action_ids"],
                           "layout":"HAND_MAJOR", "frequencies":frequencies},
        "node_ev":dict(zip(package["action_ids"], package["per_hand_ev"][index], strict=True))
                  if package["ev_status"] == "AVAILABLE" else None,
        "node_ev_basis":package.get("ev_basis"), "node_ev_unit":package.get("ev_unit"),
        "node_ev_scope":package.get("ev_scope"), "node_ev_status":package["ev_status"],
        "convergence_gap":package.get("actual_gap_bb"), "convergence_metric":package.get("convergence_metric"),
        "stability_status":package.get("stability_status", "UNKNOWN"),
        "convergence_status":package.get("convergence_status", "UNKNOWN"),
    }


def _decision_key(bound):
    """Map the source-bound hand and explicit reviewed solver configuration."""
    p = bound.provenance
    if bound.state.street != "preflop":
        raise StrategyNotFound("No verified postflop strategy lookup")
    context = p.get("strategy_context")
    if not isinstance(context, dict) or context.get("status") != "VERIFIED" or not context.get("source"):
        raise StrategyNotFound("Missing reviewed exact strategy context")
    rules = p.get("legal_rule_profile") or {}
    squid_rule = context.get("squid_rules")
    if rules.get("status")!="VERIFIED" or rules.get("squid_rules")!=squid_rule:
        raise StrategyNotFound("Strategy rules differ from the reviewed room rules")
    if squid_rule == "NONE":
        if bound.state.squid_owners or bound.state.squid_remaining not in (0,None):
            raise StrategyNotFound("Observed squid state conflicts with ordinary NLHE")
    elif squid_rule == RULE_ID:
        owners=bound.state.squid_owners
        tree=context.get("betting_tree")
        if (not isinstance(owners,tuple) or len(owners)!=9
                or any(value not in ("present","absent") for value in owners)
                or not isinstance(tree,list) or not tree
                or not isinstance(tree[0],dict)
                or set(dict(bound.snapshot.starting_stacks))!=SEATS):
            raise StrategyNotFound("Incomplete nine-seat squid evidence")
        current=observed_round(owners,bound.state.squid_remaining,dict(bound.snapshot.starting_stacks),p["blinds"][1])
        if current is None:
            raise StrategyNotFound("Squid remaining counter is missing or inconsistent")
        holders=sorted(current.holders)
        # The Schema V2 multiway model ID is part of the exact betting_tree key.
        model_id=RULE_ID+":holders="+",".join(map(str,holders))
        if len(holders)>=8 or tree[0].get("multiway_model") != model_id:
            raise StrategyNotFound("Solver squid ownership does not match this active round")
    else:
        raise StrategyNotFound("Unsupported squid rules")
    if any(rules.get(k) is None or rules.get(k) != context.get(k) for k in ("rake_percent","rake_cap")):
        raise StrategyNotFound("Reviewed fee rules differ from the exact strategy context")
    seats = context.get("seats", [])
    positions = context.get("positions", [])
    starts = dict(bound.snapshot.starting_stacks)
    order = rules.get("clockwise_dealt_seats", [])
    if (type(seats) is not list or type(positions) is not list or len(seats) != len(starts)
            or set(seats) != set(starts) or len(positions) != len(seats)
            or len(set(positions)) != len(seats) or positions[-2:] != ["SB","BB"]
            or seats[-2:] != [p["small_blind"],p["big_blind"]] or len(order)!=len(seats)
            or set(order)!=set(seats)):
        raise StrategyNotFound("Reviewed seat/position order differs from the bound roster")
    rotation = order.index(seats[0])
    if (seats != order[rotation:]+order[:rotation]
            or (len(seats) > 2 and (positions[-3] != "BTN" or seats[-3] != bound.state.dealer))
            or (len(seats) == 2 and seats[0] != bound.state.dealer)):
        raise StrategyNotFound("Review seat order and dealer cannot be mapped exactly")
    by_seat = dict(zip(seats, positions, strict=True))
    if by_seat[bound.hero_seat] != bound.position:
        raise StrategyNotFound("Reviewed position differs from bound hero position")
    path = context.get("node_path")
    history = _preflop_history(bound.ledger.entries, by_seat)
    if (type(path) is not list or len(path) != len(history)
            or any(type(i) is not int or i < 0 for i in path)
            or context.get("action_history") != history):
        raise StrategyNotFound("Reviewed node path or action history differs from the bound prefix")
    key = {k:context.get(k) for k in ("rake_percent","rake_cap","betting_tree","solver_name",
                                      "solver_version","strategy_version")}
    key.update(game_variant=p["game_type"],street=bound.state.street,position=bound.position,
               player_count=len(seats),positions=positions,stacks=[starts[s] for s in seats],
               blinds=p["blinds"],antes=[p["ante"] for _ in seats],node_path=path,
               action_history=history,data_class=p["data_class"])
    return key, context


def _preflop_history(entries, positions):
    committed = dict.fromkeys(positions, 0)
    history = []
    for entry in entries:
        if entry.kind == "ante":
            continue
        if entry.kind == "blind":
            committed[entry.seat] += entry.amount
            continue
        kind = entry.kind
        amount = entry.amount
        if kind == "wager":
            target = committed[entry.seat]+amount
            kind = "raise" if target > max(committed.values()) else "call"
            committed[entry.seat] = target
            if kind == "raise":
                amount = target
        if kind not in ("fold","check","raise","call"):
            raise StrategyNotFound("Unsupported exact action-history mapping")
        history.append({"position":positions[entry.seat],"action":kind,"amount_chips":amount})
    return history


