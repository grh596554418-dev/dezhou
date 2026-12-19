"""Exact weighted chance for the unchanged 4.11 restricted tree."""
from unittest.mock import patch
import hidden410 as h
from research49 import root,sha,save
import numpy as np,itertools,json,math
def enumerate_deals():
    types=[];scores=[];turn=[];weights=[]
    for t in itertools.product(range(2),repeat=3):
        cards=[h.R[i][j] for i,j in enumerate(t)]
        hands=[[s[:2],s[2:]] for s in cards]
        for j,c in enumerate(h.T):
            known=h.validate_cards(sum(hands,[])+h.F+[c])
            weights.append(math.prod(h.W[i] if x==0 else 1-h.W[i] for i,x in enumerate(t))/4)
            rivers=[r for r in h.DECK if r not in known]
            assert len(rivers)==42
            for r in rivers:
                a=[h.mask_rank(hand+h.F+[c,r]) for hand in hands]
                types.append(t);scores.append([sorted(a).index(v) for v in a]);turn.append(j)
    assert len(types)==1344 and np.isclose(sum(weights),1)
    return (np.array(types),np.array(scores),np.array(turn)),np.array(weights)

def aggregate(z,w):
    if len(z)==2:
        # evaluate() averages rows; fold chance mass into both players' counterfactual and realized returns.
        return tuple(v.reshape(32,42,3).mean(1)*w[:,None]*32 for v in z)
    key,i,ids,L,moves,children=z
    assert np.all(ids.reshape(32,42)==ids[::42,None])
    return key,i,ids[::42],L,moves,[aggregate(c,w) for c in children]

def assess(g,w,pi):
    ev,policy=h.evaluate(g,3,32,pi)
    del ev['paired_se']
    def visit(z,mass):
        if len(z)==2:return
        k,i,ids,L,moves,children=z
        y=np.asarray(pi[k])[ids]
        ev['reach'][k]=(mass@y).tolist()
        assert np.isclose(sum(ev['reach'][k]),mass.sum())
        for j,c in enumerate(children):visit(c,mass*y[:,j])
    visit(g,w)
    return ev,policy

def main():
    old=root/'411.json';prior=json.loads(old.read_bytes())
    deals,w=enumerate_deals()
    result=dict(source=sha(__file__),tree=sha('hidden410.py'),sampled_sha=sha(old),weights=w.tolist(),ordering='lexicographic 000..111 then T order',rivers=42,turns=h.T,ranges=h.R[:3],flop=h.F,iterations=8000)
    lines=['# 4.11 加权全枚举','', '8 组私牌按独立权重，4 张代表转牌等权，42 张合法河牌等权。共 1344 种。旧策略和新策略使用同一精确机会分布。无抽样误差，策略仍有偏离。到达率均相对根节点。','']
    for name,fish in [('chips',False),('squid',True)]:
        with patch.object(h,'chance',return_value=deals):
            full=h.game(3,0,1344,True,fish)
        g=aggregate(full,w)
        orig={k:v['rows'] for k,v in prior[name]['policy'].items()}
        before,_=assess(g,w,orig)
        expected=[.42867,.61631,.18843] if fish else [.00093,.08148,.04302]
        assert np.allclose(before['gain'],expected,atol=.00002),before
        pi=h.learn(g,3,32,result['iterations'])
        after,policy=assess(g,w,pi)
        assert all(np.allclose(np.sum(v,1),1) for v in pi.values())
        assert abs(sum(after['squid'])+(216 if fish else 0))<1e-7
        result[name]=dict(policy=policy,before=before,exact=after)
        lines+=['## '+name,'','|策略|逐座最佳偏离（筹码）|加到24|再加36|再加后转牌下注|','|---|---|---|---|---|']
        for label,e in [('原抽样',before),('枚举训练',after)]:
            r=e['reach'];q='SBbet12/raise24'
            lines.append(f"|{label}|{' / '.join('%.8f'%x for x in e['gain'])}|{r['SBbet12'][1]:.5%}|{r[q][1]:.5%}|{r[q+'/reraise36_SB_BB_call'][1]:.5%}|")
        lines.append('')
    assert sha(old)==result['sampled_sha']
    save('411_exact.json',result)
    (root/'411_exact.md').write_text('\n'.join(lines),'utf8')
    print('\n'.join(lines))
if __name__=='__main__':main()

