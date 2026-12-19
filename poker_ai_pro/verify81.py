"""Read-only numerical review before accepting a training strategy.

This checks the supplied finite game or weighted heads-up river outcomes.
It cannot certify the underlying behavioral model or a formal solver hit.
"""
from math import comb, fsum, isfinite

GAME = "restricted_maximin"
RIVER = "conditional_enumeration"
GAP = 1e-6  # Same chip-unit gap budget as the finite-game solver.
DETAIL = {
    "legacy": "历史展示数据未提供策略证书",
    "conditional_ev": "降级为条件收益估计",
    "blocked": "结算信息不全",
    "payload": "策略数据缺失或格式异常",
    "method": "策略等级或方法不一致",
    "action_rows": "行动、金额与矩阵行不一致",
    "ev_components": "筹码与鱿鱼收益之和不符",
    "settlement95": "玩法、获鱼归属或独立结算复核不符",
    "matrix": "收益矩阵或中性收益不符",
    "primal": "行动策略概率无效",
    "dual": "情景概率无效",
    "bounds": "策略上下界或差距不符",
    "value": "稳健策略价值不符",
    "policy_rows": "行动权重或最差情景收益不符",
    "enumeration": "河牌枚举条件或组合数不符",
    "probabilities": "胜平负概率无效",
    "samples": "抽样次数或有效样本无效",
    "stress": "抽样压力列或情景索引不符",
}


class _Invalid(Exception):
    pass


def _require(condition, code):
    if not condition:
        raise _Invalid(code)


def _sequence(x, n):
    return isinstance(x,(tuple,list)) and len(x)==n


def _number(x):
    return type(x) in (int,float) and isfinite(x)


def _same(a,b,tolerance=1e-9):
    return _number(a) and _number(b) and abs(a-b)<=tolerance


def _probabilities(values,n,code):
    _require(_sequence(values,n) and all(_number(x) and 0<=x<=1 for x in values)
             and abs(fsum(values)-1)<=1e-12,code)


def _rows(data):
    rows = data.get("actions")
    _require(isinstance(rows,(tuple,list)) and rows,"action_rows")
    actions = []
    for row in rows:
        _require(isinstance(row,dict),"action_rows")
        name,target = row.get("action"),row.get("target")
        _require(name in ("CALL","CHECK","FOLD","BET","RAISE","ALL_IN")
                 and type(target) is int and target>=0
                 and (name in ("CHECK","FOLD") or target>0),"action_rows")
        actions.append((name,target))
        chip,squid,total = (row.get(k) for k in ("chip_ev","squid_ev","total_ev"))
        _require(_number(chip) and _number(squid) and _same(total,chip+squid,GAP),"ev_components")
    _require(len(set(actions))==len(actions),"action_rows")
    return rows,actions


def _enumeration(data,base,rows,actions):
    record = data.get("enumeration")
    n = comb(52-5-2,2)
    _require(isinstance(record,dict) and data.get("street")=="river"
             and type(data.get("samples")) is int and data["samples"]==0
             and type(record.get("enumerated_combos")) is int and record["enumerated_combos"]==n
             and not any(k in base for k in ("solution","payoff","columns"))
             and len(rows)==2 and actions[0]==("FOLD",0) and actions[1][0]=="CALL"
             and all("policy_weight" not in r and "stress_min" not in r
                     and _same(r.get("mc95"),0.) for r in rows)
             and all(_same(rows[0][key],0.) for key in ("chip_ev","squid_ev","total_ev")),
             "enumeration")
    ranges = data.get("ranges")
    if ranges is not None:
        _require(isinstance(ranges,dict) and len(ranges)==1,"enumeration")
        opponent = next(iter(ranges.values()))
        _require(isinstance(opponent,dict) and opponent.get("legal_combos",n)==n,"enumeration")
    outcomes = record.get("outcomes")
    _require(isinstance(outcomes,dict) and set(outcomes)=={"win","tie","loss"},"probabilities")
    _probabilities(list(outcomes.values()),3,"probabilities")
    return dict(scope="weighted_river_showdown",enumerated_combos=n,
                probability_sum=fsum(outcomes.values()),detail="仅复核给定范围的河牌枚举")


def _stress(base,matrix,columns,samples,actions,policy):
    risk = base.get("sampling_risk")
    width = len(columns)
    marked = columns[-1][0]=="deep_price_stress"
    if risk is None:
        _require(not marked,"stress")
        return
    _require(isinstance(risk,dict) and risk.get("applied") is marked
             and type(risk.get("scenario_count")) is int and risk["scenario_count"]==width-int(marked)
             and risk.get("samples")==samples,"stress")
    for name in ("lead","original_lead","full_lead"):
        _require(type(risk.get(name)) is int and 0<=risk[name]<len(matrix),"stress")
    winner = max(range(len(actions)),key=lambda i:(
        policy[i],min(matrix[i]),matrix[i][0],actions[i][0]=="CHECK"))
    _require(risk["lead"]==winner
             and risk.get("changed") is (risk["lead"]!=risk["original_lead"])
             and risk.get("full_changed") is (risk["full_lead"]!=risk["original_lead"]),"stress")
    if marked:
        _require(risk.get("column")==width-1 and _same(risk.get("critical"),columns[-1][1])
                 and _sequence(risk.get("deduction"),len(matrix)),"stress")
        for row,charge in zip(matrix,risk["deduction"]):
            _require(_number(charge) and charge>=0 and _same(row[-1],row[0]-charge,GAP),"stress")


def _game(data,base,rows,actions):
    n = len(rows)
    samples = data.get("samples")
    ess = base.get("min_effective_samples")
    _require(type(samples) is int and samples>0 and _number(ess)
             and 0<ess<=samples+GAP,"samples")
    labels = base.get("actions")
    _require(_sequence(labels,n) and all(_sequence(label,2) and type(label[1]) is int
             and tuple(label)==action for label,action in zip(labels,actions)),"action_rows")
    matrix,columns = base.get("payoff"),base.get("columns")
    _require(not data.get("enumeration") and _sequence(matrix,n)
             and isinstance(columns,(list,tuple)) and columns,"matrix")
    width = len(columns)
    for j,col in enumerate(columns):
        _require(_sequence(col,2) and _number(col[1]) and col[1]>0
                 and ((_number(col[0]) and col[0]>0)
                      or (j==width-1 and col[0]=="deep_price_stress")),"matrix")
    _require(tuple(columns[0])==(1.,1.),"matrix")
    for m,row in zip(matrix,rows):
        _require(_sequence(m,width) and all(map(_number,m))
                 and _same(m[0],row["total_ev"],GAP),"matrix")
    sol = base.get("solution")
    _require(isinstance(sol,dict) and sol.get("formal") is False
             and sol.get("method")==GAME,"method")
    p,q = sol.get("policy"),sol.get("dual")
    _probabilities(p,n,"primal")
    _probabilities(q,width,"dual")
    for w,row,m in zip(p,rows,matrix):
        _require(_same(row.get("policy_weight"),w,0.) and
                 _same(row.get("stress_min"),min(m),0.),"policy_rows")
    # Independent pure best responses to each mixed strategy. The robust
    # value need not equal the payoffs under the neutral scenario.
    guaranteed = [fsum(x*y for x,y in zip(p,col)) for col in zip(*matrix)]
    exposed = [fsum(x*y for x,y in zip(q,m)) for m in matrix]
    lo,hi = min(guaranteed),max(exposed)
    gap = max(0.,hi-lo)
    _require(-1e-10<=hi-lo<=GAP and _same(sol.get("lower"),lo)
             and _same(sol.get("upper"),hi) and _same(sol.get("gap"),gap)
             and 0<=sol["gap"]<=GAP and _same(base.get("gap"),gap)
             and -1e-10<=base["gap"]<=GAP,"bounds")
    value = lo/2+hi/2
    _require(_same(sol.get("value"),value),"value")
    _stress(base,matrix,columns,samples,actions,p)
    return dict(scope="finite_game",rows=n,columns=width,lower=lo,upper=hi,
                gap=gap,value=value,neutral_value=guaranteed[0],
                detail="有限情景策略数值复核通过")


def _settlement(data, base, rows, snapshot):
    from .verify95 import review
    try:
        result = review(data, base, rows, snapshot)
    except (ArithmeticError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        raise _Invalid("settlement95") from None
    return {"ev95": result} if result is not None else {}


def verify(data, *, require_baseline=False, snapshot=None):
    """Never trust a stored verification result. Do not mutate the input."""
    method = None
    def report(status,reason,**fields):
        return dict(status=status,method=method,reason=reason,formal=False,
                    **(fields or {"detail":DETAIL[reason]}))
    try:
        _require(isinstance(data,dict),"payload")
        base = data.get("baseline")
        if base is None and not require_baseline:
            return report("skipped","legacy")
        _require(isinstance(base,dict),"payload")
        level = base.get("level")
        if base.get("method") in (GAME,RIVER,"conditional_ev"):
            method = base["method"]
        _require(base.get("formal") is False,"method")
        if level=="blocked" and method in (None,RIVER) and "solution" not in base:
            _require(all(r.get("total_ev") is None for r in data["actions"]),"method")
            return report("skipped","blocked")
        if level=="C" and method=="conditional_ev" and "solution" not in base:
            # A failed solve can still expose neutral EVs. Such rows may
            # not carry a strategy weight or an unreconciled settlement.
            rows,_ = _rows(data)
            _require(all("policy_weight" not in r and "stress_min" not in r
                         for r in rows),"method")
            return report("skipped","conditional_ev",detail=DETAIL["conditional_ev"],
                          **_settlement(data, base, rows, snapshot))
        _require(level=="B" and method in (GAME,RIVER),"method")
        rows,actions = _rows(data)
        check = _game if method==GAME else _enumeration
        game = check(data,base,rows,actions)
        settlement = _settlement(data, base, rows, snapshot)
        if method == GAME and "ev95" in settlement:
            from .scenario100 import check_pressure, decompose
            if base.get("sampling_risk"):
                try:
                    check_pressure(data, base, rows)
                except (ArithmeticError,ValueError,TypeError,KeyError,IndexError,AttributeError):
                    raise _Invalid("stress") from None
            game["scenario100"] = decompose(base, settlement["ev95"]["leader_policy"])
        return report("verified","ok",**game,**settlement)
    except _Invalid as error:
        return report("rejected",str(error))
    except (ArithmeticError,ValueError,TypeError,KeyError,IndexError,AttributeError):
        return report("rejected","payload")
