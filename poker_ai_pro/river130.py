"""Compare postflop sizes on identical hidden deals. River has its own axis."""
from .entry129 import compare,high
from .jam127 import collect


def select_size(config,street):
    return config.get("river" if street=="river" else "postflop","baseline")


def review(s,draws,seed):
    if s["street"]=="preflop":
        return
    q = compare(s,draws,seed)
    price = high(s)
    # For each wager compare its paired gain and response mix to the passive
    # continuation. An undercall or all-in call is not an aggressive sizing.
    passive = next((r for r in q["rows"] if r["move"][0] in ("CHECK","CALL")),None)
    rows = []
    for row in q["rows"]:
        kind,target = row["move"]
        if kind in ("BET","RAISE","ALL_IN") and target>price:
            rows.append(dict(move=row["move"],fraction=(target-price)/(s["row"]["pot"]+s["row"]["due"]),
                         versus_passive_bb=row["delta_bb"]-passive["delta_bb"] if passive else None,
                         all_fold=row["all_fold"],multi_call=row["multi_call"]))
    return dict(q,axis="river" if s["street"]=="river" else "postflop",
                passive=passive["move"] if passive else None,wagers=rows)


def analyze(report,*,draws=32,limit=3,seed=126):
    return collect(report,lambda s:review(s,draws,seed),priority=lambda s:s["street"]=="river",
                   limit=limit,evidence=dict(seed=seed,draws=draws,axes=["postflop","river"],
                   scope="River first. Quoted street increase divided by pot after call. "
                         "Net estimates include side pots and refunds. No automatic strategy update."))
