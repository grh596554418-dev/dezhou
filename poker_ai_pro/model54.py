"""Restricted private-information HU model. No reference strategies are loaded.

Solves check-back versus multiple bet sizes with a fold/call response.
No rake, no raises, no later bets. Forced contributions are sunk.
"""
import numpy as np
from .post_ref53 import _deals


def _prior(spot, seat):
    n=len(spot[seat])
    w=np.asarray(spot.get(seat+'_weights',np.ones(n)),float)
    if w.shape!=(n,) or not np.isfinite(w).all() or not (w>0).all():
        raise ValueError('Need a positive finite weight per private combination')
    w=w/w.max()
    return w/w.sum()


def _strategy(r):
    z=r.sum(axis=1,keepdims=True)
    return np.divide(r,z,out=np.full_like(r,1/r.shape[1]),where=z>0)


def estimate(spot, *, tolerance=.0005, limit=30000):
    """Recompute payoffs from visible cards and unconditioned private priors.

    Actions ordered as check then bets_bb. A single call policy per villain
    hand and bet size is shared across all compatible hero hands.
    """
    pot=float(spot['pot_bb'])
    cap=float(spot['effective_bb'])
    sizes=np.asarray(spot['bets_bb'],float)
    if (not np.isfinite([pot,cap]).all() or pot<=0 or sizes.ndim!=1 or not sizes.size
            or not np.isfinite(sizes).all() or not (np.diff(sizes)>0).all()
            or sizes[0]<=0 or sizes[-1]>cap or not 0<tolerance<=.01
            or type(limit)!=int or limit<1):
        raise ValueError('Invalid game parameters or numerical budget')
    eq,compat=_deals(spot)
    hw,vw=_prior(spot,'hero'),_prior(spot,'villain')
    prob=compat*np.outer(hw,vw)
    if not (prob.sum(axis=1)>0).all() or not (prob.sum(axis=0)>0).all():
        raise ValueError('Private range has zero reach')
    prob/=prob.sum()
    reach=prob.sum(axis=1)
    cond=prob/reach[:,None]
    share=(cond*eq).sum(axis=1)
    # Change in hero EV for a call rather than a fold, H x V x sizes.
    swing=eq[:,:,None]*(pot+2*sizes)-sizes-pot
    coef=cond[:,:,None]*swing
    h,v=eq.shape
    k=len(sizes)
    def hero_values(y):
        out=np.empty((h,k+1))
        out[:,0]=share*pot
        out[:,1:]=pot+np.einsum('hvk,vk->hk',coef,y)
        return out
    def defender(x):
        return np.einsum('hk,hvk->vk',x[:,1:]*reach[:,None],coef)
    hr=np.zeros((h,k+1))
    dr=np.zeros((v*k,2))
    xs=np.zeros_like(hr)
    ys=np.zeros((v,k))
    x=_strategy(hr)
    for t in range(1,limit+1):
        y=_strategy(dr)[:,1].reshape(v,k)
        values=hero_values(y)
        hr+=values-(values*x).sum(axis=1,keepdims=True)
        np.maximum(hr,0,out=hr)
        # Alternating update uses the newly computed hero strategy.
        x=_strategy(hr)
        change=defender(x)
        dr[:,0]+=(y*change).ravel()
        dr[:,1]-=((1-y)*change).ravel()
        np.maximum(dr,0,out=dr)
        xs+=t*x
        ys+=t*y
        if t%100==0 or t==limit:
            norm=t*(t+1)/2
            mix,calls=xs/norm,ys/norm
            ev=hero_values(calls)
            upper=reach@ev.max(axis=1)
            lower=pot*(1-reach@(mix[:,0]*(1-share)))+np.minimum(0,defender(mix)).sum()
            if upper-lower<=tolerance:
                break
    if upper-lower>tolerance:
        raise ArithmeticError('Unresolved restricted game gap')
    diagnostics=[]
    for i in range(h):
        mass=cond[i]@calls
        equity=(cond[i]*eq[i])@calls
        labels=[]
        for j,p in enumerate(mass):
            called=equity[j]/p if p>1e-9 else None
            # Descriptive only. A bet can deny equity as well as extract value.
            tag=('no_calls' if called is None else 'value' if called>.5 else
                 'neutral' if abs(called-.5)<1e-9 else
                 'semi_bluff' if len(spot['board'])<5 and called>.05 else 'pure_bluff')
            labels.append(dict(size_bb=float(sizes[j]),category=tag,
                call_probability=float(p),equity_when_called=None if called is None else float(called),
                blocked_call_mass=float((vw*(compat[i]==0))@calls[:,j]),
                policy_mass=float(mix[i,j+1])))
        diagnostics.append(dict(showdown_share=float(share[i]),
            blocked_mass=float(vw@(compat[i]==0)),bets=labels))
    return dict(hero_action_ev_bb=ev.tolist(),hero_policy=mix.tolist(),
                call_policy=calls.tolist(),hero_prior=reach.tolist(),
                gap_bb=float(max(0.,upper-lower)),value_bb=float(reach@(ev*mix).sum(axis=1)),
                lower_bb=float(lower),upper_bb=float(upper),iterations=t,
                method='alternating RM+ with linear averaging',diagnostics=diagnostics,
                labels='Called equity >50% value, <50% bluff proxy, nonriver >5% semi-bluff. Not intent.')
