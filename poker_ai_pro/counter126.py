"""Independent conditional rollouts using public history and a heuristic policy.

Draw a full joint deal without replacement. Weight the prefix by the product
of opponents' probabilities of the observed action classes (not exact sizes).
Replay all alternatives with the same deal and seat-local random streams.
This is a sensitivity estimate, not a solved continuation.
"""
from hashlib import sha256
from math import exp, fsum, log, sqrt
from random import Random

from .bots113 import _score
from .engine121 import snapshot
from .base73 import digest
from .g54.poker_math.cards import DECK, validate_cards
from .hand112 import play
from .quality125 import identity, spots
from .table111 import Deal, SEATS


def probability(v,odds=1.):
    """Independent smooth simulation opponent. Uses no solver EV or range."""
    score = _score(v)
    price = v.due/(v.pot+v.due)
    p = 1/(1+exp((.30+price+.04*v.raises-score)*7)) if v.due else 1.
    p = odds*p/(1-p+odds*p)
    attack = (.06+.70*score**2)/(1+.45*v.raises) if v.minimum else 0.
    return 1-p,p*(1-attack),p*attack


def category(e):
    return 0 if e["kind"]=="FOLD" else 2 if e["target"]>e["high"] else 1


def _respond(v,u,odds):
    fold,passive,_ = probability(v,odds)
    if u<fold:
        return "FOLD",0
    if v.minimum is None or u<fold+passive:
        return ("CALL" if v.due else "CHECK"),v.call
    target = max(v.minimum,v.call+round((v.pot+v.due)*.65))
    if target>=v.ceiling:
        return "ALL_IN",v.ceiling
    return ("RAISE" if v.high else "BET"),target


def sample(s,rng):
    known = validate_cards((*s["hero_cards"],*s["board"]))
    deck = rng.sample([c for c in DECK if c not in known],16+5-len(s["board"]))
    hands = [tuple(deck[i:i+2]) for i in range(0,16,2)]
    hands.insert(s["seat"]-1,s["hero_cards"])
    return Deal(0,0,s["button"],s["bb"],tuple(hands),s["board"]+tuple(deck[16:]))


def moves(s):
    return list(dict.fromkeys((a["action"],0 if a["action"]=="FOLD" else a["target"])
                              for a in s["row"]["actions"]))


def value(holders,winners,seat):
    if holders is None:
        return 0.
    held = set(holders)
    if len(winners)==1:
        held.update(winners)
    return 6. if seat in held else 6.-54./(9-len(held))


def _draw(s,d,move,stream,odds,inspect):
    hero,index = s["seat"],s["index"]
    likelihood = 0.
    reached = False
    numbers = [0]*10
    def policy(v):
        nonlocal likelihood,reached
        i = len(v.history)
        if i<index:
            e = s["history"][i]
            if (v.seat,v.street,v.pot)!=(e["seat"],e["street"],e["pot"]):
                raise ValueError("History does not replay")
            if inspect and v.seat!=hero:
                likelihood += log(probability(v)[category(e)])
            return e["kind"],e["target"]
        if i==index:
            if v.seat!=hero or v.board!=s["board"]:
                raise ValueError("Wrong decision boundary")
            if inspect and digest(snapshot(v,s["holders"])["input_snapshot"])!=s["row"]["input_sha256"]:
                raise ValueError("Prefix hash differs from training decision")
            reached = True
            return move
        numbers[v.seat]+=1
        u = Random(f"{stream}/{v.seat}/{numbers[v.seat]}").random()
        return _respond(v,u,odds if v.seat!=hero else 1.)
    result = play(d,policy,stacks=dict(zip(SEATS,s["stacks"],strict=True)))
    if not reached:
        raise ValueError("Decision never reached")
    callers = {e.seat for e in result.events[index+1:]
               if e.street==s["street"] and e.paid and e.seat!=hero}
    chips = result.net[hero]/s["bb"]
    return dict(chips=chips,squid=value(s["holders"],result.main_winners,hero),
                likelihood=likelihood,callers=len(callers),
                all_fold=not callers and result.pots[0].eligible==(hero,))


def weights(logs):
    top = max(logs)
    raw = [exp(x-top) for x in logs]
    total = fsum(raw)
    w = [x/total for x in raw]
    return w,1/fsum(x*x for x in w)


def estimate(values,w):
    mean = fsum(x*p for x,p in zip(values,w,strict=True))
    n = len(w)
    se = sqrt(n/(n-1)*fsum((p*(x-mean))**2 for x,p in zip(values,w))) if n>1 else None
    return mean,se


def evaluate(s,*,draws=32,seed=126,candidates=None,odds=1.):
    if type(draws) is not int or draws<1 or type(seed) is not int or odds not in (.8,1.,1.25):
        raise ValueError("Invalid independent rollout options")
    options = moves(s) if candidates is None else list(dict.fromkeys(candidates))
    if s["actual"] not in options:
        raise ValueError("Missing actual move")
    # Separate RNG from the generating pack. Do not use the original deal seed.
    token = f'counter126/{seed}/{s["row"]["input_sha256"]}'
    rng = Random(token)
    results = {m:[] for m in options}
    logs = []
    for j in range(draws):
        d = sample(s,rng)
        for i,m in enumerate(options):
            outcome = _draw(s,d,m,f"{token}/{j}",odds,i==0)
            results[m].append(outcome)
            if not i:
                logs.append(outcome["likelihood"])
    w,ess = weights(logs)
    reference = results[s["actual"]]
    rows = []
    for m,data in results.items():
        def difference(k):
            return [a[k]-b[k] for a,b in zip(data,reference)]
        chips,squid = difference("chips"),difference("squid")
        delta,se = estimate([a+b for a,b in zip(chips,squid)],w)
        def freq(test):
            return fsum(p for p,x in zip(w,data) if test(x))
        rows.append(dict(move=list(m),delta_bb=delta,paired_se_bb=se,
                         chip_delta_bb=estimate(chips,w)[0],squid_delta_bb=estimate(squid,w)[0],
                         all_fold=freq(lambda x:x["all_fold"]),one_call=freq(lambda x:x["callers"]==1),
                         multi_call=freq(lambda x:x["callers"]>=2)))
    return dict(identity(s),draws=draws,ess=ess,max_weight=max(w),odds=odds,rows=rows,
                best=max(rows,key=lambda row:row["delta_bb"])["move"],
                uncertainty="unavailable" if draws<2 or ess<=1 else "self_normalized_approximation")


def analyze(report,*,draws=32,limit=3,seed=126):
    if type(limit) is not int or limit<1:
        raise ValueError("Expected positive case limit")
    cases,failed = [],[]
    for s in spots(report):
        try:
            cases.append(evaluate(s,draws=draws,seed=seed))
        except (ArithmeticError,ValueError) as err:
            failed.append(dict(identity(s),reason=str(err)))
        if len(cases)+len(failed)>=limit:
            break
    return dict(status="partial" if failed else "ok" if cases else "no_cases",
                cases=cases,failed=failed,evidence=dict(draws=draws,seed=seed,
                model="class_likelihood_heuristic",scope="Alternative minus actual BB. "
                "Errors do not cover model bias, selection or missed rare paths. "
                "Squid uses equal-rate continuation."))
