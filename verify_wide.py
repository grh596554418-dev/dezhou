import wide_multi as wm
from wide_multi import *
def read(f):return json.loads((out/f).read_bytes())
def tests():
    def f(a,b):return describe([a[:2],a[2:]],[b[i:i+2] for i in range(0,len(b),2)])
    assert f('AsAh','Ks7h2d')[1]=='over' and f('6s6h','Ks7h2d')[1]=='middle'
    assert f('AhKh','QhJh2c')[3] and f('AhKh','QhJh2c')[5] and not f('AhKh','QhJh2c4c7c')[3]
    assert f('9c8s','7s6h2d')[4]==2 and f('Ah2h','3d4cKs')[4]==1
    assert f('AsKh','JsJh2s3s')[6:8]==(True,True)
    # seat 3 bets after checks; 4 calls, 1 folds, 2 calls. A later uncalled bet is refunded.
    x=np.array([[[.1,.5,.8,.5]],[[.99,.7,.01,.01]],[[.99,.01,.99,.99]]])
    s=np.array([[4,2,1,3]])
    u,t=simulate(x,s,np.zeros(4,int),True)
    assert t[0]['faced'].tolist()==[[True,True,False,True]]
    assert t[0]['paid'].tolist()==[[0,24,24,24]]
    assert t[1]['refund'][0]==18 and t[1]['live'].sum()==1 and not t[2]['faced'].any()
    assert t[1]['paid'].tolist()==t[0]['paid'].tolist()
    x[1:]=.3
    _,q=simulate(x,s[:,::-1],np.zeros(4,int),True)
    assert all(np.array_equal(v,q[0][k]) for k,v in t[0].items())
    # Two seats already folded. Seat 2 has no one left behind on turn.
    a=np.array([[[.6,.5,.01,.01]],[[.6,.4,.99,.99]],[[.2,.2,.99,.99]]])
    _,t=simulate(a,s,np.zeros(4,int),True)
    assert t[1]['call'][0,1] and t[1]['faced'].sum()==1
    for k,h in enumerate([.1,.9]):
        a=np.array([[[.7,h,.39]],[[0.,0.,0.]],[[0.,0.,0.]]])
        _,t=simulate(a,s[:,:3],np.zeros(3,int),True)
        assert t[0]['faced'][0,1] and t[0]['call'][0,1]==bool(k)
tests()
src=read('source.json')
assert all(sha(p)==v for p,v in src['sha'].items())
extra=[[.20,-.20],[.28,-.05],[.20,.05],[-.20,.20]]
wm.plans=np.vstack([plans,extra])
report=['# 宽范围全员响应补强','','本轮合成研究，未接面板。3/6，前注3，全员平跟到6，每位前注后180，按有效池3%连续抽水封顶18，未跟退回，弃牌死钱保留，排除鱿鱼。每街首个愿意下注者按强度选择小注或两倍小注（12/18/24）。按物理顺序绕回先过牌者，所有其他在局者依据自己当街强度、需跟价格、已有跟注人数和身后人数决定跟弃。无再加注。','','每人数训练2048组，两个独立批次各2048组。全169类按座位权重抽取，拒绝撞牌。对照仅区分一对与否，使用同一套阈值偏移和相同发牌。细分为成牌、对子层级、最高底牌档、听花、听顺缺张数、A花色阻断和牌面配对/同花/连张。少于8次的状态不单独拟合，和其余状态共用预设强度函数。稀疏统计覆盖全部发牌街座，包括未到达街次。','','逐座在5组下注/跟注阈值偏移内轮换优化2轮，整手共用。偏离为单座替换整套方案所得增量，非自由最佳响应。另在未训练的4套阈值上压力测试。表中偏离为两批逐座最大值。','','|人数|跟弃机会|跟注|弃牌|共同面对同座同额时改变跟弃|稀疏率|五方案偏离|扩展压力偏离|','|---|---|---|---|---|---|---|---|']
allrows={}
for n in range(3,10):
    data=read(str(n)+'.json');pol=np.array(data['policy'])
    count=np.zeros((3,n),int);result=[];diff=shared=rare=0
    for j,z in enumerate(data['seeds']):
        if not j:continue
        rows,ranks,c=deal(n,2048,z['seed'])
        x,coarse,_,_=features(rows)
        ev,u,tr=evaluate(x,ranks,pol)
        assert np.allclose(u.mean(0),z['fine']['ev'])
        assert np.allclose(np.array(ev['alternatives'])[:,:5],z['fine']['alternatives'])
        for d in ev['counts']:
            count+=np.array([d[k] for k in ['faced','call','fold']])
        for d in z['changes']:diff+=d['changed_call'];shared+=d['shared_face']
        rare+=sum(z['rare_per_street'])
        delta=[]
        for i in range(n):
            switched=x.copy();switched[:,:,i]=coarse[:,:,i]
            delta.append(u[:,i]-simulate(switched,ranks,pol)[0][:,i])
        delta=np.array(delta)
        result.append(dict(only_self_change=delta.mean(1).tolist(),only_self_se=(delta.std(1,ddof=1)/2048**.5).tolist(),seed=z['seed'],gain=z['fine']['gain'],stress=ev['gain'],stress_se=ev['se'],stress_alt=ev['alternatives'],control=z['control']['gain']))
    assert np.all(count[0]==count[1]+count[2]) and count[0].min()>0
    hi=lambda k:max(max(v[k]) for v in result)
    report.append(f"|{n}|{count[0].sum()}|{count[1].sum()}|{count[2].sum()}|{diff}/{shared}|{rare/(4096*3*n):.2%}|{hi('gain'):.4f}|{hi('stress'):.4f}|")
    allrows[n]=dict(per_seat_faced_call_fold=count.tolist(),per_deal_reach=(count[0]/4096).tolist(),runs=result)
    print(n,hi('stress'),flush=True)
report+=['','3至8人首座在两批中先过牌后面对下注均弃牌（方案3的下注门槛不高于跟注门槛），不是没有行动机会。其余方案允许跟注。该结构会导致策略被针对。','机会按座位×街次累计，一手可多次。共同面对条件只要求下注者和金额相同，前序行动可以不同。分人数文件内 counts 为各街逐座次数，除以每批2048即无条件到达率。ev 为各座从翻牌起算的增量净值，paired_change 是细分减粗分的差，各座净值之和为翻牌起始池减抽水。验证内择优会引入噪声，不能据零偏离声称均衡。','运行 rerun_wide.cmd，验证与扩展压力结果见 stress.json，覆盖与对照见3.json至9.json。']
report+=['','## 仅本座切换的配对EV差（细分减粗分）','','其他座位保留本次细分与同一策略，实际后续响应可随本座动作改变。两批合并4096手，按座号列均差±标准误。粗分只替换强度函数，不是此前整版模型。']
for n,d in allrows.items():
    a,b=d['runs']
    mean=(np.array(a['only_self_change'])+b['only_self_change'])/2
    ss=sum(2047*2048*np.square(o['only_self_se'])+2048*(np.array(o['only_self_change'])-mean)**2 for o in [a,b])
    se=np.sqrt(ss/(4095*4096))
    d.update(delta=mean.tolist(),se=se.tolist())
    report.append(f"- {n}人 "+' / '.join(f'{m:.3f}±{e:.3f}' for m,e in zip(mean,se)))
savefile('stress.json',dict(extra=extra,results=allrows))
(out/'report.md').write_text('\n'.join(report),'utf8')

