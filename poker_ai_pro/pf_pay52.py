"""Batched settlement matching v50 offline assumptions, 3/6/3 only."""
import numpy as np
from .seat_rules import rotate_after
from .foundation import observed_round
from .squid57 import forecast


def continuations(state, weights):
    """Index 0 means no award. All nine seats retain future risk, even after folding."""
    current=forecast(state,weights)
    values={0:current['transfer']}
    for s in range(1,10):
        values[s]=(values[0] if s in state.holders else
                   forecast(state.after_hand(s),weights)['transfer'])
    return current,values


class Cash:
    def __init__(self,bound,players,*,squid_weights=None):
        self.players=players
        self.bb=bound.provenance['blinds'][1]
        posted=bound.ledger.balances('blind','wager')
        self.start=np.array([posted[s] for s in players])
        self.ante=sum(bound.ledger.balances('ante').values())
        self.dead=[v for s,v in posted.items() if s not in players and v]
        order=rotate_after(bound.provenance['legal_rule_profile']['clockwise_dealt_seats'],bound.state.dealer)
        self.order=[players.index(s) for s in order if s in players]
        self.requested=bound.provenance['game']=='classic-squid'
        self.fish=observed_round(bound.state.squid_owners,bound.state.squid_remaining,order,self.bb) if self.requested else None
        if self.fish:
            self.current,values=continuations(self.fish,squid_weights)
            self.future=np.array([[values[i][s] for s in players] for i in range(10)])

    def settle(self, path, ranks):
        active=path['active']
        bets=path['wagers'].astype(np.int64,copy=True)
        n,m=active.shape
        # Refund to a sole unmatched wager, allowing already folded chips to match.
        top=np.partition(bets,-2,axis=1)[:,-2]
        if self.dead:
            if max(self.dead)>bets.max(axis=1).min():
                raise ValueError('Dead wager above all current bets')
            top=np.maximum(top,max(self.dead))
        if np.any((bets>top[:,None]) & ~active):
            raise ValueError('Unmatched wager attributed to folded seat')
        np.minimum(bets,top[:,None],out=bets)
        total=bets.sum(axis=1)+sum(self.dead)+self.ante
        count=active.sum(axis=1)
        if not count.min():
            raise ValueError('No claimant')
        fee=np.where(count>1,np.minimum(3*self.bb,3*total//100),0)
        cash=(self.start-bets).astype(float)
        fish=np.zeros_like(cash) if self.fish else None
        todo=np.arange(n)
        eligible=active
        previous=0
        for layer in range(m):
            limit=np.where(eligible,bets[todo],np.iinfo(np.int64).max).min(axis=1)
            gross=np.minimum(bets[todo],limit[:,None]).sum(axis=1)+self.ante
            for dead in self.dead:
                gross+=np.minimum(dead,limit)
            part=gross-previous
            paid=np.minimum(fee[todo],part)
            fee[todo]-=paid
            prize=part-paid
            best=np.where(eligible,ranks[todo],-1).max(axis=1)
            win=eligible & (ranks[todo]==best[:,None])
            times=win.sum(axis=1)
            share,odd=np.divmod(prize,times)
            transfer=win*share[:,None]
            if odd.any():
                for j in self.order:
                    extra=(odd>0)&win[:,j]
                    transfer[:,j]+=extra
                    odd-=extra
            cash[todo]+=transfer
            # Realization is an explicit EV adjustment outside the chip ledger.
            if layer==0 and self.fish:
                winner=np.where(times==1,np.asarray(self.players)[win.argmax(axis=1)],0)
                fish[:]=self.future[winner]
            if layer==0:
                adjustment=np.zeros(n)
            adjustment[todo]+=transfer[:,0]*(eligible.sum(axis=1)>1)*(path['realization'][todo]-1.)
            remaining=gross<total[todo]
            if not remaining.any():
                break
            todo=todo[remaining]
            previous=gross[remaining]
            eligible=active[todo] & (bets[todo]>limit[remaining,None])
            if not eligible.any(axis=1).all():
                raise ValueError('Unclaimed side pot')
        if not np.all(cash.sum(axis=1)==self.ante+sum(self.dead)+self.start.sum()-np.where(count>1,np.minimum(3*self.bb,3*total//100),0)):
            raise ValueError('Chip conservation failure')
        return cash,fish,adjustment
