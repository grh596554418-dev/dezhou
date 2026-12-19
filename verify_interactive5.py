from interactive5 import *
import re
def verify(n):
    r=json.loads((root/f'interactive_{n}.json').read_bytes())
    assert r['source']==sha('interactive5.py') and r['engine']==sha('hidden410.py')
    p=r['policy'];ev=r['test']['audit']
    rows,scores,cov=deal(n,640,52100+n)
    assert cov==r['test']['coverage']
    g,logs=tree(rows,scores)
    assert json.loads(json.dumps(logs))==r['leaves']
    again,_=evaluate(g,n,len(rows),{k:v['rows'] for k,v in p.items()})
    np.testing.assert_allclose(again['gain'],ev['gain'])
    for key,log in logs.items():
        live=list(range(1,n+1));w=[6]*n
        for t,k in enumerate(key.split('/')[1:]):
            assert k[0]=='FTR'[t] and len(live)>1
            start=min((n-3)*t//2,max(0,len(live)-3))
            actors=live[start:start+3]
            if k[1:]=='XX':continue
            who,bet,d=map(int,re.findall('[0-9]+',k))
            assert who==actors[int('X' in k)]
            assert d==(actors[2] if len(actors)==3 else next(i for i in actors if i!=who))
            if k.endswith('F'):live.remove(d)
            if len(live)>1:
                for i in live:w[i-1]+=bet
        assert sorted(log['layers'][0][1])==live and log['paid']==w
        assert sum(x[0] for x in log['layers'])==sum(w)+3*n
        assert all(set(x[1])<=set(live) for x in log['layers'])
    # Same hole and street prefix must map to identical rows even if future cards are permuted.
    def ids(z,last,out):
        if len(z)==2:return
        key,i,a,L,m,children=z
        if 'FTR'.index(key.split('/')[-1][0])>last:return
        out[key]=a
        for child in children:ids(child,last,out)
    for cut in (0,1):
        altered=[]
        for h,b in rows[:5]:
            deck=[c for c in DECK if c not in b and c not in sum((list(x[1]) for x in h),[])]
            altered.append((h,b[:3+cut]+deck[:2-cut]))
        x={};y={};ids(g,cut,x);ids(tree(altered,scores[:5][::-1])[0],cut,y)
        assert x.keys()==y.keys() and all(np.array_equal(x[k][:5],y[k]) for k in x)
    seat=np.zeros(n);rates={s:Counter() for s in 'FTR'}
    for key,(l,u) in ev['reach'].items():
        m=p[key]['moves'];seat[p[key]['seat']-1]+=l+u
        t=key.split('/')[-1][0]
        for name,a in zip(m,[l,u]):rates[t][name]+=a
        assert np.allclose(np.sum(p[key]['rows'],axis=1),1)
    assert min(seat)>0 and all(v['fold']>0 and v['call']>0 for v in rates.values())
    for s,x in rates.items():
        assert abs(sum(y for k,y in x.items() if k.startswith('bet'))-x['fold']-x['call'])<1e-8
    return dict(seat_decisions=seat.tolist(),rates=rates,gain=ev['gain'],train=r['train']['audit']['gain'],terminals=len(logs))
data={n:verify(n) for n in range(3,10)}
save('interactive_reach.json',data)
lines=['# 5.3–5.4 交互版','','合成局面，九座以内，3/6 前注3，每人起始183，翻前全员平跟6。每街轮换指定三座，前面未指定者过牌。第一人可过牌或选择两个尺寸，过牌后第二人可过牌或下小注。第三人可跟弃，其余在局者按顺序固定跟注。只余两人时另一人为防守者，弃牌则退未跟注。未选座位无加注权限。已弃投入留池。三街小注为12、18、24，大注翻倍。抽水3%封顶18连续按比例，不含鱿鱼。','','同5.1权重，使用自身截至当前街是否达到一对的历史位和公开行动路径。公共牌具体花色、精确牌力及下注后再加均未建模。每人数训练320组50轮，独立验证640组。样本空行等概率。验证集内逐座最佳偏离存在选优噪声，未收敛。','','|人数|终局数|训练最大偏离|验证逐座偏离|翻/转/河弃牌率|翻/转/河跟注率|','|---|---|---|---|---|---|']
for n,d in data.items():
    def vals(a):return '/'.join(f'{x:.4f}' for x in a)
    def rates(a):return vals([d['rates'][t][a] for t in 'FTR'])
    lines.append(f"|{n}|{d['terminals']}|{max(d['train']):.4f}|{vals(d['gain'])}|{rates('fold')}|{rates('call')}|")
lines+=['','比率相对全部发牌，不以已下注次数为分母。席位决策次数含尺寸选择。策略和路径见 interactive_人数.json，汇总见 interactive_reach.json。运行 rerun5.cmd 重算。']
(root/'interactive.md').write_text('\n'.join(lines),'utf8')
print(lines[-3])

