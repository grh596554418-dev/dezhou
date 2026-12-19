"""Read-only preflight. Final decision eligibility remains an engine responsibility."""
import re
import sqlite3
from contextlib import closing
from .g54.strategy.sqlite_lookup import _verified_package, digest, encode
from .g54.poker_math.squid_round import RULE_ID
from .g54.ev_pipeline import _evidence


def inspect_bundle(engine):
    needed = {}
    for (source, frame), item in engine.contexts.items():
        if not isinstance(source,str) or not re.fullmatch("[0-9a-f]{64}",source) or type(frame)!=int or frame<0:
            raise ValueError("缺少有效帧来源")
        eq = item.get("equity_context") or {}
        node = eq.get("strategy_package_hash")
        if not isinstance(node,str) or not re.fullmatch("[0-9a-f]{64}",node):
            raise ValueError("缺少策略与范围的绑定哈希")
        needed.setdefault(node,[]).append(item)
    if not needed:
        raise ValueError("策略包没有决策场景")
    matches = 0
    with closing(sqlite3.connect(engine.strategy.path.as_uri()+"?mode=ro",uri=True,timeout=.5)) as db:
        for key_hash,encoded,body,checksum,raw,config,log in db.execute(
                "SELECT key_hash,key_json,package,package_hash,raw,config,conversion_log FROM nodes"):
            if checksum not in needed:
                continue
            if not all(isinstance(z,bytes) and z for z in (encoded,body,raw,config,log)) or digest(encoded)!=key_hash:
                raise ValueError("策略节点键或证据缺失")
            package,_ = _verified_package((encoded,body,checksum,raw,config,log),encoded)
            if (package["street"]!="preflop" or package["data_class"]!="VERIFIED"
                    or package["model_label"]!="EXACT_SOLVER"):
                raise ValueError("仅支持已核验的精确翻前策略")
            for item in needed.pop(checksum):
                check_binding(item,package,checksum)
                matches += int(item["game"]==engine.game and item["blinds"]==engine.blinds)
    if needed:
        raise ValueError("未找到关联策略节点")
    if not matches:
        raise ValueError("玩法或盲注不匹配")
    return matches


def check_binding(item,p,checksum):
    ctx=item["strategy_context"]
    rules=item["legal_rule_profile"]
    variant=RULE_ID if item["game"]=="classic-squid" else "NONE"
    if (ctx.get("status")!="VERIFIED" or not ctx.get("source") or rules.get("status")!="VERIFIED"
            or ctx.get("squid_rules")!=variant or rules.get("squid_rules")!=variant
            or item["blinds"]!=[3,6] or p["blinds"]!=item["blinds"]
            or ctx.get("config_sha256")!=p["artifacts"]["raw_config_sha256"]
            or any(ctx.get(k)!=p[k] for k in ("positions","action_history","node_path","betting_tree",
                "action_order","solver_name","solver_version","strategy_version","rake_percent","rake_cap"))):
        raise ValueError("策略与场景配置不一致")
    ranges=item["equity_context"]["ranges"]
    if not ranges or not all(_evidence(r["baseline"]) and r["baseline"].get("source_type")=="VERIFIED"
                             and r["baseline"].get("kind")=="GTO_BASELINE_RANGE" for r in ranges.values()):
        raise ValueError("缺少对手基线范围证据")
    ev=item["ev_context"]
    model=ev["model"]
    if (not _evidence(model) or not _evidence(ev["settlement"]) or not ev.get("trees")
            or model.get("package_hash")!=checksum or model.get("data_class")!="VERIFIED"
            or rules.get("settlement_sha256")!=digest(encode(ev["settlement"]))
            or model.get("tree_sha256")!=digest(encode({k:ev.get(k) for k in ("sizes","settlement","trees")}))):
        raise ValueError("EV 模型或结算证据未绑定")
