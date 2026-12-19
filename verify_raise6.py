from raise6 import *
import importlib.util
first=root.parent/'phase5_raise_first'
def read(p):return json.loads(p.read_bytes())
def tests():
    # first wager 12, short raise 18, two calls, no reopening for original bettor
    x=np.array([[[.62,.99,.6,.6]],[[.6,.4,.6,.01]],[[.1,.4,.6,.1]]])
    scores=np.array([[1,4,3,2]])
    v,tot,log,lay=sim((x,np.zeros_like(x,bool)),scores,[0]*4,[174,18,174,174],True)
    t=trace(log,lay,0)
    assert [z[3] for z in t['actions'][:5]]==[12,18,18,18,18]
    assert not t['actions'][4][-1]
    assert t['layers'][0]==[108,[2,3]] and t['layers'][-1][1]==[3]
    assert not limit(18,12,12,174,174)[0] and limit(24,12,12,174,174)[0]
    assert limit(12,12,0,18,174)==(True,18,18)
    assert limit(12,12,0,174,36)==(True,24,36)
    z=x.copy();z[1:]=.95
    _,_,other,ll=sim((z,np.zeros_like(z,bool)),scores[:,::-1],[0]*4,[174,18,174,174],True)
    assert t['actions'][:5]==trace(other,ll,0)['actions'][:5]
    z[:]=.1;z[0,0,:3]=[.61,.92,.95]
    _,_,l,ly=sim((z,np.zeros_like(z,bool)),scores,[0]*4,detail=True)
    q=trace(l,ly,0)
    assert [a[3] for a in q['actions'][:3]]==[12,24,36]
    z[:]=.1;z[0,0,0]=.61
    _,_,l,ly=sim((z,np.zeros_like(z,bool)),scores,[0]*4,detail=True)
    assert trace(l,ly,0)['actions'][4][2]==12
    return dict(short=t,reraise=q,refund=trace(l,ly,0))
def runall():
    result=dict(tests=tests(),plans=plans.tolist(),source={str(p):sha(p) for p in [Path('raise6.py'),first/'raise6.py',Path('study51.py'),Path('wide_features.py'),Path('wide_multi.py')]},cases={})
    spec=importlib.util.spec_from_file_location('initial',first/'raise6.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    lines=['# 顺序加注与首座防守','','独立合成研究。3/6，每座前注3并平跟6，翻牌剩174，连续抽水3%封顶18含弃牌池。无鱿鱼。每街最多开注、加注、再加注各一次，满加注按前次完整增量，未满加注不单独重开。上限为本座与可覆盖对手的较小街总额；低于最小加注且非自己全下时省略该加注。跟弃继续至闭合。不同深度仅专项测试。','','训练640组，每座依次尝试12组整手阈值一次，留出两批各1024组，另6组压力测试。旧五方案使用原发布参数，新旧行动树不同。干燥未配对牌面、身后仍有人可行动时，所有训练方案允许高牌力先过牌，阈值0.57或0.67；随后按价格、强度及加注次数防守。未指定动作频率。','','|人数|初版同牌弃/跟/加|新版机会|弃/跟/加|首座EV差±标准误 对旧五方案|对初版|对只强制首座过牌后弃|12/18方案最大偏离|','|---|---|---|---|---|---|---|---|']
    for n in range(3,10):
        new=read(root/f'{n}.json');orig=read(first/f'{n}.json')
        counts=[];prev=[];deltas=[];gaps=[]
        for run in new['runs']:
            X,S,_=prepare(n,1024,run['seed'])
            val,t,_,_=sim(X,S,new['policy'],detail=True)
            assert t.tolist()==run['counts']
            a,ta,_,_=mod.sim(X,S,orig['policy'],detail=True)
            prev.append(ta[0]);counts.append(t[0])
            b=old.simulate(X[0],S,np.array(new['legacy']))[0]
            c=sim(X,S,new['policy'],ablate=True)[0]
            deltas.append(np.array([val[:,0]-v[:,0] for v in [b,a,c]]))
            gaps.append(np.array(run['gains']))
        ids=np.sum(counts,0);prior=np.sum(prev,0)
        assert ids[1]==sum(ids[2:5]) and min(ids[2:5])>0
        d=np.concatenate(deltas,1);mu=d.mean(1);se=d.std(1,ddof=1)/len(d[0])**.5
        g=np.mean(gaps,axis=0)
        result['cases'][n]=dict(prior=prior.tolist(),now=ids.tolist(),means=mu.tolist(),se=se.tolist(),gain12=g[:,:12].max(1).tolist(),gain18=g.max(1).tolist())
        f=lambda u:'/'.join(map(str,u[2:5]))
        lines.append(f"|{n}|{f(prior)}|{ids[1]}|{f(ids)}|"+'|'.join(f'{a:.2f}±{b:.2f}' for a,b in zip(mu,se))+f"|{g[:,:12].max():.2f}/{g.max():.2f}|")
    lines+=['','统计每次首座先过牌后首次面对下注，含相同一手不同街。EV差均为新版减对应对照，每手筹码。偏离在两批合并后择优，未证明收敛。每个数字文件含种子、策略、行动样例和逐座反制收益。counts 依次为行动数、过牌后机会、弃、跟、加、首次加注、再加注。','复跑 rerun_raise6.cmd，需保留 phase5_raise_first 及 phase5_wide。']
    (root/'report.md').write_text('\n'.join(lines),'utf8')
    (root/'validation.json').write_text(json.dumps(result,allow_nan=False),'utf8')
    print(*lines[-9:-2],sep='\n')
if __name__=='__main__':runall()


