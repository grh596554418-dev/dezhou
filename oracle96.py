"""Optional independent audit. python -B oracle96.py pokerkit-0.7.8-py3-none-any.whl"""
import hashlib, json, random, sys
from pathlib import Path
from poker_ai_pro.g54.poker_math.cards import DECK, showdown_ranks
from poker_ai_pro.g54.poker_math.settlement import layer_pots, payout
from poker_ai_pro.pf_draw52 import rank7
from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION

SHA="e95fbe6b4aac97ac90511e622be6040fd26bbee082b29d64c633834bac1a1779"

def order(values):
    return sorted((sorted(k for k,v in values.items() if v==score)
                   for score in sorted(set(values.values()))), key=lambda seats: values[seats[0]])

def audit(wheel, seed=9600):
    if hashlib.sha256(wheel.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Wrong PokerKit wheel")
    sys.path.insert(0,str(wheel.resolve()))
    import pokerkit as pk
    if not pk.__file__.startswith(str(wheel.resolve())):
        raise RuntimeError("Unexpected PokerKit import")
    rng=random.Random(seed)
    auto=tuple(x for x in pk.Automation if x.name not in ('HOLE_DEALING','BOARD_DEALING','CARD_BURNING'))
    hands=ties=layers=0
    differences=[]
    for i in range(320):
        n=2+i%8
        cards=rng.sample(DECK,52)
        if i%19==0:
            fixed=['As','Ks','Qs','Js','Ts']
            cards=fixed+[c for c in cards if c not in fixed]
        board=cards[:5]
        holes={s:cards[3+2*s:5+2*s] for s in range(1,n+1)}
        ref={s:pk.StandardHighHand.from_game(''.join(h),''.join(board)) for s,h in holes.items()}
        fast=dict(zip(holes,rank7([[DECK.index(c) for c in board+h] for h in holes.values()])))
        if not order(fast)==order(ref)==order(showdown_ranks(board,holes)):
            raise ArithmeticError(('rank',i))
        hands+=n
        ties+=int(len(order(ref)[-1])>1)
        if n<3:
            continue
        # First actor pushes, all others can call for their full stacks.
        chips=[rng.randint(5,100) for _ in holes]
        chips[2]=chips[0]=101
        game=pk.NoLimitTexasHoldem.create_state(auto,False,0,(1,2),2,tuple(chips),n)
        for h in holes.values():
            game.deal_hole(''.join(h))
        game.complete_bet_or_raise_to(101)
        for _ in range(n-1):
            game.check_or_call()
        for j,street in enumerate([board[:3],board[3:4],board[4:]]):
            game.burn_card(cards[-1-j])
            game.deal_board(''.join(street))
        pots=layer_pots({},dict(enumerate(chips,1)),holes,merge=True)
        ours=[payout(pots,[0]*len(pots),fast,n,s) for s in holes]
        if game.status or list(game.stacks)!=ours:
            # PokerKit excludes killed hands before merging pot layers.
            # Independently reconstruct both odd-chip allocation conventions.
            amounts=[]
            alt=[0]*n
            for low,high in zip([0]+sorted(set(chips)),sorted(set(chips))):
                live=[s for s in holes if chips[s-1]>=high]
                winners=[s for s in live if ref[s]==max(ref[k] for k in live)]
                gross=(high-low)*len(live)
                q,r=divmod(gross,len(winners))
                for j,s in enumerate(winners):
                    alt[s-1]+=q+(j<r)
                if amounts and amounts[-1][0]==winners:
                    amounts[-1][1]+=gross
                else:
                    amounts.append([winners,gross])
            merged=[0]*n
            for winners,gross in amounts:
                q,r=divmod(gross,len(winners))
                for j,s in enumerate(winners):
                    merged[s-1]+=q+(r if j==0 else 0)
            if game.status or alt!=ours or merged!=list(game.stacks):
                raise ArithmeticError(('unexplained payout',i,game.stacks,ours))
            differences.append(dict(index=i,chips=chips,separate=ours,merged=merged))
        layers+=1
    return dict(version=LIVE_PANEL_VERSION,oracle="PokerKit 0.7.8",wheel_sha256=SHA,seed=seed,
                deals=320,hands=hands,tied_winners=ties,all_in_payouts_no_rake=layers,policy_differences=differences,unexplained=0)

if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
