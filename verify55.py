from squid55 import *
from extra58 import sim as original
for i in range(1,10):
    assert payment(i)[i-1]==-288 and np.sum(payment(i)==36)==8 and payment(i).sum()==0
assert payment(None) is None
live=np.ones((3,9),bool);score=np.zeros((3,9));score[0,0]=1;score[1,1]=1
assert utility(live,score,[1,2],None,ones) is None
v,p,_=utility(live,score,[1,2],'solo',ones)
np.testing.assert_allclose(v[0],payment(2));np.testing.assert_allclose(v[1],payment(1))
assert v[2,0]==-126
live[0,0]=False
assert utility(live,score,[1,2],'solo',ones)[0][0,0]==-126
X,S,_=prepare(9,128,55888)
np.testing.assert_allclose(sim(X,S,start(9))[0],original(X,S,start(9))[0])
lines=['# 5.5 经典鱿鱼离线研究','','九座均发牌，3/6，前注3，5或8人时其余座位已弃，前注仍归池。入翻牌者已平跟6，剩174。3%抽水封顶18，连续金额，未匹配退回。按上轮参数初始化，各座按顺序在五种有限策略中做一次优化，训练768手，样本增益大于一个标准误才替换。纯筹码和含鱼目标分别优化。同牌独立验证两批各1024手。不保证收敛。','','唯一未持鱼者付288，其余各收36。获鱼假设为未持鱼者独赢主池获一只，无摊牌收池也算；平分不获。未来付款在余下无鱼者之间按权重分配，基准等权。仅估计本轮终局转账，不模拟未来手牌。未知状态返回未知。敏感性固定策略改结算，none表示本手不发鱼，showdown仅摊牌独赢，half和double改变1号未来付款权重。','','下表为含鱼策略减纯筹码策略，双方同样计入鱿鱼终局。首座每手筹码均差，行动变化含其他座位引发的路线变化。','','|在局|未持有|剩余|参数改变座位|首座行动变化手数|牌池差|鱿鱼差|合计差±标准误|两批合计差|敏感性合计区间|','|---|---|---|---|---|---|---|---|---|---|']
summary={}
for n in [9,5,8]:
    p=out/f'lock{n}.json';d=read(out/f'{n}.json');lock=read(p)
    assert sha(p)==d['lock'] and sha('squid55.py')==d['source']
    assert start(n)==lock['base']
    if n!=9:assert lock['chip'][0]==lock['base'][0]
    assert len(set(x['seed'] for x in d['runs'])|{55100+n})==3
    for k,sc in lock['scenarios'].items():
        rows=[a['rows'][k] for a in d['runs']]
        for a in rows:
            for tag in ['baseline','adapted']:
                e=a[tag]
                assert abs(sum(e['squid']))<1e-8 and abs(sum(e['payer'])-1)<1e-8
                np.testing.assert_allclose(e['sum'],np.array(e['chips'])+e['squid'][:n])
            np.testing.assert_allclose(a['sensitivity']['none']['squid'],0,atol=1e-9)
        changed=[i+1 for i,(a,b) in enumerate(zip(lock['chip'],lock['policies'][k][0])) if a!=b]
        c,f,z=[np.mean([x['paired'][field][0] for x in rows]) for field in ['chips','squid','total']]
        pair=[x['paired']['total'][0] for x in rows]
        se=(sum(1023*1024*x['paired']['se'][0]**2+1024*(x['paired']['total'][0]-z)**2 for x in rows)/2047/2048)**.5
        sens={m:float(np.mean([x['sensitivity'][m]['total'][0] for x in rows])) for m in rows[0]['sensitivity']}
        count=sum(x['paired']['changed'][0] for x in rows)
        summary[f'{n}_{k}']=dict(changed=changed,chip=c,fish=f,total=z,se=se,sensitivity=sens)
        lines.append(f"|{n}|{sc[0]}|{len(sc[0])-1}|{changed}|{count}|{c:.3f}|{f:.3f}|{z:.3f}±{se:.3f}|{pair[0]:.2f}/{pair[1]:.2f}|{min(sens.values()):.2f}~{max(sens.values()):.2f}|")
lines+=['','绝对牌池和鱿鱼EV、付款概率、逐座行动次数与配对差见各人数JSON。终局期望含固定身份转账，同身份作差才代表策略改变。两批反号或区间跨零的局面不宜据此调整正式策略。','复跑 rerun55.cmd。']
(out/'summary.json').write_text(json.dumps(summary),'utf8')
(out/'report.md').write_text('\n'.join(lines),'utf8')
print(*lines[9:14],sep='\n')
