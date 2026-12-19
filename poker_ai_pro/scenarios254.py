"""Deterministic offline drills. Only view() and holders cross the solver boundary."""
from collections import Counter
from dataclasses import asdict
from random import Random

from . import batch115 as batch, bots113, engine121, evidence251, hand112, table111
from .g54.poker_math.cards import RANKS
from .g54.poker_math.hand_masks import mask_rank
from .seat_rules import PREFLOP_POSITIONS, positions_by_seat

OPEN = (*PREFLOP_POSITIONS[9],"BTN","SB")
PRE = ("open","multi_call","isolate","3bet","4bet","5bet","vs_all_in","blind_defense")
POTS = ("single_raised","3bet_pot","4bet_pot")
TEXTURES = ("dry","wet","flush","straight","paired")
STRENGTH = ("strong","medium","draw","air")
RIVER = ("river_value","river_catch","river_bluff")
DEPTHS = ("short","shallow","standard","deep","very_deep","ultra_deep")
SCENARIOS = (*PRE,*POTS,*TEXTURES,*STRENGTH,*RIVER,"heads_up","multiway",*DEPTHS,
             "contest","high_stakes")
MIXED = ("open",)*7+SCENARIOS


def _connected(cards,width):
    ranks = {RANKS.index(c[0])+2 for c in cards}
    if 14 in ranks:
        ranks.add(1)
    return max(len(ranks.intersection(range(low,low+width))) for low in range(1,16-width))


def _texture(board):
    if not board:
        return "none"
    if len({c[0] for c in board})<len(board):
        return "paired"
    suits = max(Counter(c[1] for c in board).values())
    if suits>=3:
        return "flush"
    if _connected(board,3)==3:
        return "straight"
    if suits==2 and _connected(board,5)>=3:
        return "wet"
    if suits==1 and _connected(board,5)<3:
        return "dry"
    return "mixed"


def _strength(hand,board):
    if not board:
        return "preflop"
    cards = hand+board
    rank = mask_rank(cards)
    if len(board)==5 and rank==mask_rank(board):
        return "board"
    if rank[0]>=3 or rank[0]==2 and len(set(c[0] for c in board))==len(board):
        return "strong"
    if len(board)<5 and (max(Counter(c[1] for c in cards).values())==4 or _connected(cards,5)==4):
        return "draw"
    return "medium" if rank[0] else "air"


def _deal(seed,bb,button,hero,scenario,street):
    # Reject only by visible board and target seat's cards. Other hands and runout are never queried.
    wanted = dict(zip(RIVER,("strong","medium","air"))).get(scenario,scenario)
    for trial in range(10000):
        deal = table111.deal(seed+trial,button=button,bb=bb)
        board = deal.board[:dict(preflop=0,flop=3,turn=4,river=5)[street]]
        if wanted in TEXTURES and _texture(board)!=wanted:
            continue
        if wanted in STRENGTH:
            if _strength(deal.holes[hero-1],board)!=wanted:
                continue
            if len({c[0] for c in board})!=len(board):
                continue
        return deal
    raise ValueError("Could not sample requested visible cards")


def _plan(scenario,index,rng):
    # A script lists voluntary preflop actions by position, in units of BB.
    # Nonparticipants fold to the live wager. None marks a call, 'jam' the full stack.
    hero,opp,street = "BTN","BB","preflop"
    if scenario=="open":
        hero = OPEN[index%len(OPEN)]
        route = [(hero,3)]
    elif scenario=="multi_call":
        opp = "UTG"
        route = [(opp,3),("LJ",None),("CO",None),(hero,None)]
    elif scenario=="isolate":
        opp = "UTG"
        route = [(opp,None),("LJ",None),(hero,5)]
    elif scenario in ("3bet","vs_all_in"):
        opp = "CO"
        route = [(opp,"jam" if scenario=="vs_all_in" else 3),
                 (hero,None if scenario=="vs_all_in" else 8)]
    elif scenario=="blind_defense":
        hero,opp = ("BB" if index%2==0 else "SB"),"BTN"
        route = [(opp,3),(hero,None)]
    elif scenario=="4bet":
        route = [(hero,3),(opp,7),(hero,12)]
    elif scenario=="5bet":
        hero,opp = "BB","BTN"
        route = [(opp,2),(hero,4),(opp,7),(hero,11)]
    else:
        street = ("river" if scenario in RIVER else "flop" if scenario in TEXTURES else
                  rng.choice(("flop","turn")) if scenario in STRENGTH else
                  rng.choice(("flop","turn","river")))
        route = [(hero,3)]
        if scenario in ("multiway","contest"):
            route.insert(0,("CO",None))
            route.extend([("SB",None),(opp,None),("CO",None)])
        elif scenario=="3bet_pot":
            route.extend([(opp,7),(hero,None)])
        elif scenario in ("4bet_pot","high_stakes"):
            a,b = (20,60) if scenario=="high_stakes" else (6,10)
            route.extend([(opp,a),(hero,b),(opp,None)])
        else:
            route.append((opp,None))
    return hero,opp,street,route


def _holders(hero,opp,index,rng,scenario,players):
    if scenario=="random":
        return sorted(rng.sample(table111.SEATS,rng.randrange(8)))
    if scenario=="contest":
        return sorted(players[p] for p in ("UTG","UTG+1","UTG+2","LJ","HJ"))
    remaining = (1,2,4)[index%3]
    held = [s for i,s in enumerate((hero,opp)) if (index//3)&(1<<i)]
    others = [s for s in table111.SEATS if s not in (hero,opp)]
    return sorted(held+rng.sample(others,8-remaining-len(held)))


def _passive(v):
    return ("CALL" if v.due else "CHECK"),v.call


def _bet(v,amount):
    if v.minimum is None:
        raise ValueError("No raise available")
    if amount>=v.ceiling:
        return "ALL_IN",v.ceiling
    return ("RAISE" if v.high else "BET"),max(v.minimum,amount)


def _generate(seed,index,bb,squid,scenario):
    batch.integer("seed",seed,0)
    batch.integer("index",index,0)
    if (type(bb)!=int or bb not in (4,6) or type(squid)!=bool
            or scenario not in (*SCENARIOS,"mixed","random")):
        raise ValueError("Invalid drill settings")
    kind = MIXED[index%len(MIXED)] if scenario=="mixed" else scenario
    rng = Random(f"drill254/{seed}/{index}/{scenario}")
    button = rng.choice(table111.SEATS)
    players = {p:s for s,p in positions_by_seat(button,table111.SEATS).items()}
    hp,op,street,route = _plan(kind,index,rng)
    hero,opp = players[hp],players[op]
    depth = (DEPTHS.index(kind) if kind in DEPTHS else 5 if kind=="high_stakes" else index%6)
    stack = rng.randint(*((17,20),(25,49),(60,95),(120,195),(230,390),(450,650))[depth])*bb
    stacks = dict.fromkeys(table111.SEATS,stack)
    holders = _holders(hero,opp,index,rng,kind,players) if squid else None
    deal = _deal(rng.getrandbits(128),bb,button,hero,kind,street)
    bots = bots113.build_policy("balanced",seed=rng.getrandbits(64),hand=0,holders=holders)
    chosen = []
    def policy(v):
        if kind=="random":
            # Online hazard, including a forced stop before a possible last decision.
            funded = sum(v.stacks[s-1]>0 for s in v.active)
            terminal = (funded<=2 and v.due>0 or v.last and v.street=="river")
            if not chosen and (terminal or rng.random()<.08):
                chosen.append(v)
            return bots(v)
        if chosen:
            return bots(v)
        if v.street=="preflop":
            if not route or route[0][0]!=v.position:
                return ("FOLD",0) if v.due else _passive(v)
            _,multiple = route.pop(0)
            if street=="preflop" and not route:
                chosen.append(v)
            if multiple is None:
                return _passive(v)
            return _bet(v,v.ceiling if multiple=="jam" else multiple*v.bb)
        if v.street==street:
            if v.seat==hero:
                chosen.append(v)
                if kind in ("river_value","river_bluff"):
                    return _bet(v,v.pot*2//3)
                return _passive(v)
            if v.seat==opp and kind not in ("river_value","river_bluff"):
                return _bet(v,max(v.bb,v.pot//3))
        return _passive(v)

    result = hand112.play(deal,policy,stacks=stacks,evidence251=True,holders251=holders)
    v, = chosen
    if kind!="random" and (v.seat!=hero or v.street!=street or route):
        raise ValueError("Script missed its legal target")
    if kind=="random":
        opp = v.facing[2] if v.facing else next(s for s in v.active if s!=v.seat)
    steps = result.evidence251["actions"]
    seq = len(v.history)+1
    target = dict(seq=seq,seat=v.seat,street=v.street,before=steps[seq-1]["before"],
                  history=[asdict(e) for e in v.history],bb=bb,button=button)
    pre_count = sum(e.street=="preflop" and e.target>e.high for e in v.history)
    pot = ("unraised" if not pre_count else POTS[pre_count-1] if pre_count<=3 else "5bet_plus")
    labels = dict(scenario=kind,position=v.position,street=v.street,depth=DEPTHS[depth],pot=pot,
                  players="heads_up" if len(v.active)==2 else "multiway",
                  texture=_texture(v.board),strength=_strength(v.hand,v.board))
    effective = target["before"]["effective"]
    labels["effective_depth"] = DEPTHS[sum(effective>v.bb*x for x in (20,50,100,200,400))]
    if squid:
        labels.update(hero_fish="held" if v.seat in holders else "open",
                      opponent_fish="held" if opp in holders else "open",
                      remaining=str(8-len(holders)) if len(holders)>=6 else "3+")
    row = dict(schema=254,seed=seed,index=index,bb=bb,squid=squid,scenario=scenario,
               holders=holders,opponent=opp,labels=labels,stack_bb=stack//bb,liability_bb=48 if squid else 0,
               target=target,evidence251=result.evidence251)
    return row,v


def generate(seed,index,*,bb=6,squid=True,scenario="mixed"):
    row,_ = _generate(seed,index,bb,squid,scenario)
    return dict(row,digest=batch._digest(row))


def view(row):
    """Regenerate a trusted public-prefix view, including only this seat's cards."""
    data = dict(row)
    digest = data.pop("digest",None)
    if digest!=batch._digest(data):
        raise ValueError("Damaged drill")
    expected,v = _generate(*(data[k] for k in ("seed","index","bb","squid","scenario")))
    if batch._digest(expected)!=digest or evidence251.verify(data["evidence251"])["status"]!="verified":
        raise ValueError("Drill differs from its replay")
    engine121.snapshot(v,data["holders"])
    return v


def verify(row):
    try:
        view(row)
        return True
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):
        return False
