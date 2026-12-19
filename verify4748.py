from research47 import *
def stress(n,m,t):
    policy=np.array(n['policy'])
    mass=m[:,:,0]*np.array(n['weights'])
    mass/=mass.sum()
    p=n['pot'];v=max([6]+[a for _,a in n['prefix']])
    hc=6 if n['actor']=='BB' else 0
    net=lambda x:x-min(.03*x,18)
    win=net(p+v-hc)-(v-hc)
    moves={};options=[np.zeros(169)]
    total=np.zeros(4)
    for i,name in enumerate(n['actions'][1:],1):
        target=int(name.split('_')[-1])
        pay=target-hc;due=target-v
        if not np.any(policy==i) or not due:
            moves[name]='unreached' if not np.any(policy==i) else 'no_response'
            if np.any(policy==i):options.append(np.array(n['runs'][1]['ev'])[:,i])
            continue
        reach=mass*(policy==i)[:,None]
        denom=reach.sum(0)
        pot=net(p+pay+due)
        def gains(x):return (reach*((1-x[:,:,1])*pot-due)).sum(0)
        train,test=gains(m),gains(t)
        y=(train>0).astype(float)
        fixed=np.array(n['response'][str(target)])
        y[denom==0]=fixed[denom==0]
        h=pot*t[:,:,1]-pay
        def payoff(z):return (reach*(h*z+win*(1-z))).sum()/reach.sum()
        base,br=payoff(fixed),payoff(y)
        gain=(test*(y-fixed)).sum()/reach.sum()
        oracle=(test.clip(0)-test*fixed).sum()/reach.sum()
        options.append((mass*(h*y+win*(1-y))).sum(1)/mass.sum(1))
        total+=reach.sum()*np.array([base,br,gain,oracle])
        moves[name]=dict(reach=reach.sum(),before=base,after=br,response_gain=gain,oracle_gain=oracle,classes=[dict(hand=c,call=int(y[j]),train=train[j]/d,test=test[j]/d) if d else None for j,(c,d) in enumerate(zip(classes,denom))])
    # Unreachable opponent classes/branches have no observed posterior. Do not infer off-path calls.
    if n['name'] in ('open','limps'):
        assert np.all(policy==len(n['actions'])-1) and np.all(denom>0)
        moves['jam_or_fold_reoptimization_gain']=float(mass.sum(1)@np.maximum(options[-1],0)-total[1])
    return moves

def main():
    d=json.loads((out/'preflop.json').read_bytes())
    a=np.load(out/'strata.npz')
    assert hashlib.sha256((out/'strata.npz').read_bytes()).hexdigest()==d['strata_sha']
    for m in [a['train'],a['test']]:
        assert np.all(m[:,:,0].sum(1)==np.array([len(groups[c])*1225 for c in classes]))
    results={}
    lines=['# 4.7–4.8 离线研究','','3/6、每座前注3、抽水3%封顶18，连续金额，含翻前弃牌池。仅筹码。无真实历史或正式策略。','','## 翻前','','每对牌类以首家代表花色加对手所有相容组合计权，两批各48次均匀抽取对手相容花色和剩余牌面。训练选本方最大EV，验证独立重估。固定响应为价格和假设强度函数，单一响应者，跟注后过牌到底。权重、响应、固定弃牌位置、逐动作EV与标准误见 preflop.json。最大损失为验证批重新选动作相对原动作的最大单类差，含抽样噪声。','','|局面|可比动作|验证改选类数|最大损失|','|---|---|---|---|']
    for n,s in zip(d['nodes'],scenarios):
        assert n==json.loads(json.dumps(node(s,[a['train'],a['test']])))
        if n['name'] in ('limps','large_callers'):
            assert n['call_unmodeled_matched'] and not any(x.startswith('call') for x in n['actions'])
        lines.append(f"|{n['name']}|{', '.join(n['actions'])}|{n['changed']}|{n['max_loss']:.3f}|")
        results[n['name']]=stress(n,a['train'],a['test'])
    lines+=['','多人平跟、大额开池多人已跟的平跟分支未建模，已排除。3bet 位置 UTG 已投18需补至54，4bet 位置 UTG、UTG1 已投18和54需补至132，均假设弃牌。无人入池平跟后假设小盲弃、大盲过。面对全下不允许再加。','','## 固定响应反制','','按实际出招后的相容组合给每类对手计算跟注与弃牌差，训练选反制，独立批评估。未走到的动作不外推。反制后本方仅允许改弃牌。']
    for name in ['open','limps']:
        q=results[name];j=next(v for k,v in q.items() if k.startswith('jam'))
        lines.append(f"- {name} 全部169类全下，反制前 {j['before']:.3f}，反制后 {j['after']:.3f}，对手偏离收益 {j['response_gain']:.3f}，本方可改弃牌增益 {q['jam_or_fold_reoptimization_gain']:.3f}。")
    (out/'counter.json').write_text(json.dumps(results,indent=2),'utf8')
    lines+=['','## 翻后','','固定公开假设底牌，翻牌后首位过牌或下注12、24，其他座位观察此前响应逐座跟弃，随后过牌到底。每个尺寸倒推全部历史，0弃1跟。首位过牌也检查两个下注子树。两批512次独立抽样，另枚举全部无序转河（无后续决策）。矩阵轴为训练、验证、枚举 × 尺寸 × 响应二进制路径 × 座位。逐座偏离见 multi.json。','','|人数|枚举数|首位过牌/下12/下24 EV|后座路径12/24|枚举最大偏离|训练策略独立验证最大偏离|','|---|---|---|---|---|---|']
    data=json.loads((out/'multi.json').read_bytes())
    for k,e in data['cases'].items():
        n=int(k);p=out/f'n{k}.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==e['matrix_sha256']
        v=np.load(p)['values']
        assert v.shape==(3,2,2**(n-1),n)
        for i in range(2):
            for mask in range(2**(n-1)):
                paid=(1+mask.bit_count())*(12+12*i) if mask else 0
                assert np.allclose(v[:,i,mask].sum(1),9*n-min(18,.03*(9*n+paid)))
        def worst(o):return max(o['gain'],*(max(b['all_prefix_gain']) for b in o['branches']))
        z=e['exact']['evaluation'][2];b=e['sample']['evaluation'][1]
        assert worst(z)<1e-8
        lines.append(f"|{k}|{e['boards']}|{','.join('%.3f'%x for x in z['first'])}|{'/'.join(x['response'] for x in z['branches'])}|{worst(z):.6f}|{worst(b):.3f}|")
    lines+=['','全路径响应策略组合数为 3 × 2^(2 × (2^(人数−1)−1))，采用倒推，无需逐个展开完整策略组合。结果仅对固定手牌、规定动作及终局有效。非隐藏手牌均衡，不含鱿鱼效用。','复跑 python research47.py、python research48.py、python verify4748.py。']
    (out/'report.md').write_text('\n'.join(lines),'utf8')
    print(*[l for l in lines if l.startswith('- ') or l.startswith('|9')],sep='\n')
if __name__=='__main__':main()

