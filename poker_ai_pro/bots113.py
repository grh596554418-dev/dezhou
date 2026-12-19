"""Database-free simulation opponents. No access to future cards."""
from hashlib import blake2b
from math import exp, isfinite
from .pf_ranges import strength
from .prebase73 import TIGHT
from .g54.poker_math.cards import RANKS
from .g54.poker_math.hand_masks import mask_rank

SEATS = tuple(range(1,10))
LIMITS = dict(tightness=(-.4,.4), aggression=(0,1), bluff=(0,1), trap=(0,1),
              size=(.1,3), shove_bb=(0,100), pursuit=(0,1))
# Tightness is an additive threshold. Size is a fraction of pot after calling.
STYLES = {key:dict(zip(LIMITS,row,strict=True)) for key,row in {
    "nit":           (.14,.55,.01,.05,.60, 7,.04),
    "tag":           (.055,.85,.05,.04,.75, 9,.08),
    "lag":           (-.08,.87,.17,.03,.85,10,.10),
    "loose_passive": (-.09,.19,.01,.08,.45, 3,.05),
    "station":       (-.19,.10,.00,.05,.40, 0,.07),
    "bluffer":       (-.03,.78,.43,.02,1.0, 8,.10),
    "trapper":       (.02,.70,.04,.76,.60, 5,.08),
    "short_stack":   (.04,.72,.04,.01,.65,22,.10),
    "squid":         (-.01,.73,.08,.07,.72,10,.65),
    "balanced":      (.00,.64,.05,.10,.65, 8,.12),
}.items()}

# Keep the original ten-style reference distribution for legacy estimators.
TRAINING_STYLES = {**STYLES,
    "holder_conservative": dict(STYLES["balanced"]),
    "chaser_aggressive": dict(STYLES["balanced"]),
    "unorthodox": dict(STYLES["lag"],bluff=.31,trap=.41,size=1.55),
    "profile": dict(STYLES["balanced"],tightness=.05,aggression=.52,bluff=.025,pursuit=.06)}


def parameters(style="balanced", **overrides):
    """Return a normalized JSON-compatible recipe, rejecting unknown controls."""
    if isinstance(style,dict):
        config = {**style,**overrides}
        return parameters(config.pop("style","balanced"),**config)
    if style not in TRAINING_STYLES or not overrides.keys() <= LIMITS.keys():
        raise ValueError("Unknown style or bot parameter")
    values = {**TRAINING_STYLES[style],**overrides}
    for k,x in values.items():
        lo,hi = LIMITS[k]
        if type(x) not in (int,float) or not isfinite(x) or not lo <= x <= hi:
            raise ValueError("Invalid bot parameter: "+k)
    return dict(style=style,**values)


def _score(v):
    if not v.board:
        return strength(v.hand,v.stack/v.bb)
    cards = (*v.board,*v.hand)
    rank = mask_rank(cards)
    high = max(RANKS.index(c[0])+2 for c in v.board)
    own = {RANKS.index(c[0])+2 for c in v.hand}
    draw = len(v.board)<5 and any(sum(c[1]==s for c in cards)==4 for s in {c[1] for c in v.hand})
    if len(v.board)==5 and rank == mask_rank(v.board):
        return .30
    if rank[0]>=2:
        if rank[0]==2 and not own.intersection(rank[1:3]):
            return .32
        return min(.99,.72+.05*rank[0])
    if rank[0]==1 and rank[1] in own:
        return (.70 if rank[1]>=high else .51)+.08*draw
    return .28+.13*(14 in own)+.23*draw


def make_bot(style="balanced", *, seed=0, hand=0, holders=None, open_players=None, **overrides):
    base = parameters(style,**overrides)
    held = None if holders is None else frozenset(holders)
    if open_players is not None and (type(open_players) is not int or open_players<2):
        raise ValueError("Expected at least two players without badges")
    prefix = f"bots113/{seed}/{hand}/"
    def policy(v):
        cfg=base
        if held is not None:
            if base["style"]=="holder_conservative" and v.seat in held:
                cfg=dict(base,tightness=min(.4,base["tightness"]+.145),
                         aggression=.55*base["aggression"],bluff=.3*base["bluff"])
            elif base["style"]=="chaser_aggressive" and v.seat not in held:
                cfg=dict(base,pursuit=max(.74,base["pursuit"]),bluff=min(1,base["bluff"]+.12),
                         aggression=min(1,base["aggression"]+.31))
        # Local decision number, so a change in another seat's path never
        # consumes a draw from this seat's stream. No process-global RNG.
        number = sum(event.seat==v.seat for event in v.history)
        raw = blake2b(f"{prefix}{v.seat}/{number}".encode(),digest_size=16).digest()
        u,w,b,t = (int.from_bytes(raw[i:i+4],"big")/2**32 for i in range(0,16,4))
        pre = not v.board
        score = _score(v)
        price = v.due/(v.pot+v.due)
        pressure = .045*min(v.raises,4) + .42*price
        early = TIGHT.get(v.position,0) if pre else 0.
        incentive = 0.
        if held is not None and v.seat not in held:
            incentive = cfg["pursuit"] * (1.5/(open_players or (9-len(held))))
        threshold = (.46 if pre else .335)+pressure+early+cfg["tightness"]-incentive
        # Bluff, value aggression and slow-play are separate controls.
        attack = v.minimum is not None
        bluff = attack and score<.59 and b < cfg["bluff"]/(1+v.raises)
        keep = score>=.92 or u < 1/(1+exp((threshold-score)/.061))
        if v.due and not keep and not bluff:
            return "FOLD",0
        passive = ("CALL" if v.due else "CHECK",v.call)
        if not attack or score>=.79 and t<cfg["trap"]:
            return passive
        edge = score+incentive-.045*v.raises
        if pre and v.stack<=cfg["shove_bb"]*v.bb and edge>.59:
            return "ALL_IN",v.ceiling
        frequency = cfg["aggression"]*max(.04,min(1.,(edge-.37)*3.2))
        if not bluff and w>=frequency:
            return passive
        target = max(v.minimum,v.call+round(cfg["size"]*(v.pot+v.due)))
        if target>=v.ceiling:
            return "ALL_IN",v.ceiling
        return ("RAISE" if v.call else "BET",target)
    return policy


def build_policy(styles, *, seed, hand, holders=None):
    if isinstance(styles,str):
        styles = [styles]*9
    if isinstance(styles,dict):
        if set(styles)!=set(SEATS) or any(type(k) is not int for k in styles):
            raise ValueError("Need nine integer seat ids")
        specs = [styles[i] for i in SEATS]
    else:
        specs = list(styles)
        if len(specs)!=9:
            raise ValueError("Need exactly nine styles")
    bots = [s if callable(s) else make_bot(s,seed=seed,hand=hand,holders=holders) for s in specs]
    return lambda view: bots[view.seat-1](view)


def play_hand(seed, styles="balanced", *, hand=0, button=1, bb=6, stacks=None, holders=None):
    from .table111 import deal
    from .hand112 import play
    return play(deal(seed,hand,button=button,bb=bb),
                build_policy(styles,seed=seed,hand=hand,holders=holders),stacks=stacks)
