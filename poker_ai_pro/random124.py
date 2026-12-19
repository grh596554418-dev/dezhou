"""Reproducible randomized cash tables, one verified engine seat, eight bots."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from . import batch115 as batch, bots113, engine121, hand112, round114, search118, table111, training121
from .g54.poker_math.squid_round import SquidRound

DEPTHS = (15,25,40,60,80,100,150,200,300)


def layout(seed,bb=6):
    batch.integer("seed",seed,0)
    if type(bb) is not int or bb not in (4,6):
        raise ValueError("Use 2/4 or 3/6")
    rng = Random(f"layout124/{seed}")
    others = rng.sample(sorted(bots113.STYLES),8)
    stacks = [bb*rng.choice(DEPTHS)]
    for style in others:
        depths = DEPTHS[:2] if style=="short_stack" else DEPTHS
        stacks.append(bb*rng.choice(depths))
    return dict(seat=1,button=1+(-seed)%9,others=others,stacks=stacks)


def _game(c,number,owners):
    seat,bb,seed = c["seat"],c["bb"],c["seed"]
    deal = table111.deal(seed,number,button=c["button"],bb=bb)
    log = []
    sampler = f"rollout124/{c['stream']}/{number}"
    def policy(view):
        key = int.from_bytes(sha256(f"{sampler}/{len(log)}".encode()).digest()[:8],"big")
        return engine121.policy(recipe=c["recipe"],holders=owners,samples=c["samples"],
                                seed=key,log=log,styles251=dict(enumerate(c["others"],2)))(view)
    act = bots113.build_policy([policy,*c["others"]],seed=seed,hand=number,holders=owners)
    result = hand112.play(deal,act,stacks=dict(enumerate(c["stacks"],1)),evidence251=True,holders251=owners)
    if (len(log)!=sum(e.seat==seat for e in result.events) or
            any(r["status"]!="ready" or r["verification"]!="verified" for r in log)):
        raise RuntimeError("Unverified decision in randomized hand")
    if sum(result.net.values())!=-result.rake:
        raise ArithmeticError("Hand did not conserve chips")
    award = payments = later = None
    if owners is not None:
        state,award = round114.advance(SquidRound(frozenset(owners),bb),result)
        payments = state.transfers
        later = sorted(state.holders)
    external = payments[seat] if payments else (0 if owners is None else None)
    seats = bots113.SEATS
    data = dict(hand=number,button=deal.button,position=deal.positions[seat-1],holders=owners,engine_seat251=seat,
                hero_cards=deal.holes[seat-1],board=result.board,log=log,sampler=sampler,evidence251=result.evidence251,
                events=[asdict(e) for e in result.events],chips=result.net[seat],
                net_by_seat=[result.net[s] for s in seats],transfers=external,
                payments_by_seat=[payments[s] for s in seats] if payments else None,
                rake=result.rake,main_winners=result.main_winners,award=award,after=later)
    return json.loads(json.dumps(data,allow_nan=False))


def play(seed,*,squid=False,samples=400,bb=6,max_hands=128,checkpoint=None,ledger=None,
         stream=0,recipe="baseline",should_stop=None):
    """Return one full hand/round. Reuse stream for paired comparisons.

    stream is a simulation repetition number, independent of the deal seed.
    A checkpointed partial round resumes on the next unplayed hand.
    """
    table = layout(seed,bb)
    batch.integer("stream",stream,0)
    c = training121._config("run",seed,1,squid,samples,bb,max_hands,1,[recipe],[table["others"]])
    c.update(table,schema=124,recipe=recipe,stream=stream)
    search118.reserve(ledger,"train",seed,seed+1,None)
    folder = Path(checkpoint) if checkpoint is not None else None
    key = batch._digest(c)
    if folder:
        folder.mkdir(parents=True,exist_ok=True)
        training121._saved(folder/"config.json",key,lambda:c)
    games = []
    owners = () if squid else None
    for number in range(max_hands if squid else 1):
        if should_stop and should_stop():
            raise TimeoutError("Hand boundary")
        path = folder/f"hand-{number}.json" if folder else None
        game = training121._hand251(path,key,lambda:_game(c,number,owners))
        games.append(game)
        if game["transfers"] is not None:
            break
        owners = tuple(game["after"])
        key = batch._digest([key,game])
    chips = sum(g["chips"] for g in games)
    payment = games[-1]["transfers"]
    complete = payment is not None
    net = chips+payment if complete else None
    unit = dict(table,seed=seed,recipe=recipe,complete=complete,chips=chips,net=net,
                transfers=payment,rake=sum(g["rake"] for g in games),games=games)
    return dict(c,units=[unit],incomplete=int(not complete),complete=int(complete),
                actual_hands=len(games),decisions=sum(len(g["log"]) for g in games),
                mean_bb=net/bb if complete else None,ci95=None,se=None)


def main():
    import argparse
    p = argparse.ArgumentParser(description="Single offline randomized engine practice")
    p.add_argument("--seed",type=int,default=124)
    p.add_argument("--samples",type=int,default=400)
    p.add_argument("--squid",action="store_true")
    p.add_argument("--bb",type=int,choices=(4,6),default=6)
    p.add_argument("--root",type=Path,default=batch.home())
    a = p.parse_args()
    result = play(a.seed,squid=a.squid,samples=a.samples,bb=a.bb,
                  ledger=a.root/"holdout119",checkpoint=a.root/"random124"/f"{a.seed}-{a.squid}-{a.bb}-{a.samples}")
    print(batch._json(result))


if __name__=="__main__":
    main()
