from hidden410 import *
from research49 import root,prev
import json
def read(n):return json.loads((root/(n+'.json')).read_bytes())
a,b,c=map(read,['49','410','411'])
assert a['source']==sha('research49.py') and b['source']==c['source']==sha('hidden410.py')
assert a['strata']==sha(prev/'strata.npz') and a['prior']==sha(prev/'preflop.json')
lines=['# 4.9 至 4.11 离线研究','','所有局面均按未收敛处理。金额为筹码，3/6，每人前注3，抽水3%封顶18，连续金额并假设弃牌池抽水。非正式策略。','','## 4.9 翻前联合优化','','双方169类，阻断加权，尺寸可见，保留4.7固定弃牌座位和两个未建模的多人平跟分支。双方独立计算抽水后收益，用正悔值匹配迭代3000次。训练与验证各48次/牌类对。全下占比按组合与对手范围加权。面对全下仅可跟弃。','','|局面|全下率|训练偏离 本方/对手|验证偏离 本方/对手|','|---|---:|---|---|']
fmt=lambda x:'/'.join('%.5f'%i for i in x)
for name,v in a['results'].items():
    x=np.array(v['hero']);y=np.array(v['response'])
    assert np.allclose(x.sum(1),1) and y.shape==(x.shape[1]-1,169) and np.all((y>=0)&(y<=1))
    for s in ('train','test'):
        m=np.array(v[s]['villain_weighted_call_advantage'])
        assert abs((np.maximum(m,0)-y*m).sum()-v[s]['gain'][1])<1e-8
    lines.append(f"|{name}|{v['jam']:.3%}|{fmt(v['train']['gain'])}|{fmt(v['test']['gain'])}|")
lines+=['','## 4.10 隐藏底牌','','各座两种牌按独立权重抽样，冲突时整组拒绝重抽。翻前均跟到6，翻牌首位过牌到底或下12，后座按自身牌和此前跟弃选择，随后过牌到底。每人数训练384组100轮，验证768组。偏离为验证样本内逐座最佳响应增益，包含重新择优的抽样噪声。','','|人数|训练最大|验证最大|验证逐座|','|---|---:|---:|---|']
def check(v,n,cross,fish):
    pi={k:r['rows'] for k,r in v['policy'].items()}
    for k,r in v['policy'].items():
        assert np.allclose(np.sum(r['rows'],1),1)
        assert len(r['rows'])==(8 if cross and ('calls' in k or 'SB_BB_call' in k) else 2)
    for i,s in enumerate(['train','test']):
        N=v['samples'][i]
        z=game(n,v['seeds'][i],N,cross,fish)
        ev,_=evaluate(z,n,N,pi)
        assert np.allclose(ev['gain'],v[s]['gain']) and np.allclose(ev['chips'],v[s]['chips'])
        if fish:assert abs(sum(ev['squid'])+216)<1e-8
for key,v in b['cases'].items():
    n=int(key);check(v,n,False,False)
    assert len(v['policy'])==2**(n-1)
    lines.append(f"|{n}|{max(v['train']['gain']):.5f}|{max(v['test']['gain']):.5f}|{fmt(v['test']['gain'])}|")
lines+=['','## 4.11 九座发牌三人入翻牌','','六位已弃只贡献前注，三位各投6，底池45。SB下12，BB跟或加至24，BTN可再加至36，其余补齐。转牌仅四张代表牌，SB过牌到底或下30，BB固定跟，BTN跟弃，河牌摊牌。信息集只含自身牌、公开行动及已发转牌，牌面与范围见411.json。训练1024组320轮，独立验证2048组。','','无鱼者为第一、三座。假设无鱼者独赢时取得末只，否则双方等概率付款。终局一人付288，其余八人各收36。鱿鱼值是期望终局转账，六名已弃持鱼者合计收216。两个模型分别重求，非相同策略下直接叠加。','','|目标|加至24|再加至36|再加后转牌下注|牌池逐座|鱿鱼逐座|验证逐座偏离|','|---|---:|---:|---:|---|---|---|']
for s in ['chips','squid']:
    v=c[s];check(v,3,True,s=='squid')
    e=v['test'];r=e['reach'];q='SBbet12/raise24'
    assert r[q][1]>0 and r[q+'/reraise36_SB_BB_call'][1]>0
    lines.append(f"|{s}|{r['SBbet12'][1]:.3%}|{r[q][1]:.3%}|{r[q+'/reraise36_SB_BB_call'][1]:.3%}|{fmt(e['chips'])}|{fmt(e['squid'])}|{fmt(e['gain'])}|")
lines+=['','到达率相对全部发牌样本。纯筹码栏未计鱿鱼，零表示排除该项。验证偏离配对标准误见 paired_se，不含选优偏差。未覆盖全范围多人、多街任意尺寸、真实获鱼判定。','复跑 rerun49_411.cmd，需要4.7的 preflop.json 和 strata.npz。']
(root/'report.md').write_text('\n'.join(lines),'utf8')
print('OK')

