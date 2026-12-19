"""Public board and private card structure at a decision prefix, no history lookup."""
from collections import Counter
from functools import lru_cache
from itertools import combinations

from .foundation import best_rank, validate_cards
from .g54.poker_math.cards import DECK, RANKS

NAMES = ("high_card", "pair", "two_pair", "trips", "straight", "flush",
         "full_house", "quads", "straight_flush")
WINDOWS = [frozenset("A2345")] + [frozenset(RANKS[i:i+5]) for i in range(9)]


def texture(board):
    counts = Counter(c[0] for c in board)
    suits = Counter(c[1] for c in board)
    match = max(suits.values())
    maximum = max(len(w.intersection(counts)) for w in WINDOWS)
    return dict(high=max(counts,key=RANKS.index), paired=max(counts.values())>1,
                multiplicity=sorted(counts.values(),reverse=True),
                suits=dict(suits), monotone=len(suits)==1, rainbow=match==1,
                max_same_suit=match, flush_possible=match>=3,
                straight_possible=maximum>=3, max_in_straight=maximum)


@lru_cache(maxsize=48)
def _opponents(board):
    return tuple((a,b,best_rank(board+(a,b)))
                 for a,b in combinations([c for c in DECK if c not in board],2))


def _blockers(board,hero,rank):
    opponents = _opponents(board)
    nuts = max(r for _,_,r in opponents)
    before = Counter(r for _,_,r in opponents)
    after = Counter(r for a,b,r in opponents if a not in hero and b not in hero)
    stronger = sum(n for r,n in after.items() if r>rank)
    return nuts, dict(combos_before=len(opponents), combos_remaining=after.total(),
                      nut_combos_before=before[nuts], nut_combos_remaining=after[nuts],
                      nut_combos_removed=before[nuts]-after[nuts],
                      available_best_rank=max(after),
                      stronger_removed=sum(n-after[r] for r,n in before.items() if r>rank),
                      stronger_remaining=stronger, tied_remaining=after[rank],
                      weaker_remaining=after.total()-stronger-after[rank],
                      category_removed={NAMES[k]:sum(n-after[r] for r,n in before.items()
                                                    if r[0]==k) for k in range(9)})


def _straight(cards):
    ranks = {c[0] for c in cards}
    return max((i for i,w in enumerate(WINDOWS,5) if w<=ranks),default=0)


def describe(board,hero):
    """All opponent counts are physical combinations at this street, not weighted ranges.

    Straight/flush completions are one-card structural possibilities using a hole
    card to beat the public structure. They may overlap and are not clean outs.
    Conditional cards are counterfactuals, never an observed continuation.
    """
    board,hero=tuple(board),tuple(hero)
    if len(board) not in (3,4,5) or len(hero)!=2:
        raise ValueError("Expected 3 to 5 public and 2 private cards")
    known=validate_cards(board+hero)
    rank=best_rank(known)
    nuts,block=_blockers(tuple(sorted(board)),hero,rank)
    draw=dict(straight=[],flush=[],straight_flush=[],category_upgrades=[],
              backdoor_flush_suits=[])
    next_cards={}
    if len(board)<5:
        suits=Counter(c[1] for c in known)
        if len(board)==3:
            draw['backdoor_flush_suits']=sorted(s for s,n in suits.items()
                                               if n==3 and any(h[1]==s for h in hero))
        previous=_straight(known)
        for card in DECK:
            if card in known:
                continue
            public=board+(card,)
            future=known+(card,)
            new=best_rank(future)
            plays=len(public)==5 and best_rank(public)==new
            completed=[]
            if not previous and _straight(future)>_straight(public):
                completed.append("straight")
            suit=card[1]
            if suits[suit]==4 and any(h[1]==suit for h in hero):
                completed.append("flush")
            if new[0]==8 and rank[0]!=8 and not plays:
                completed.append("straight_flush")
            if new[0]>rank[0]:
                draw["category_upgrades"].append(card)
            for k in completed:
                draw[k].append(card)
            next_cards[card]=dict(texture=texture(public),rank=new,made=NAMES[new[0]],
                                  improves=new>rank,plays_board=plays,completed=completed)
    return dict(texture=texture(board),hero_rank=rank,made=NAMES[rank[0]],
                plays_board=len(board)==5 and best_rank(board)==rank,
                nut_rank=nuts,is_nuts=rank==nuts,unbeatable=not block["stronger_remaining"],
                blockers=block,draws=draw,next_cards=next_cards)
