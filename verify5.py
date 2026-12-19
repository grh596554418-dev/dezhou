from study53 import *
import re
def read(name):return json.loads((root/name).read_bytes())
def check(r,n,pre):
    assert r['engine']==sha('hidden410.py')
    assert r['train']['coverage']['seed']!=r['test']['coverage']['seed']
    p=r['policy'];assert set(x['seat'] for x in p.values())==set(range(1,n+1))
    for v in p.values():
        assert np.allclose(np.sum(v['rows'],axis=1),1)
    for run in ['train','test']:
        c=r[run]['coverage']
        for seat in c['seats']:
            assert sum(seat['counts'].values())==c['accepted']
            assert len(set(seat['physical_seen']))==seat['physical']<=1326
        assert min(r[run]['audit']['gain'])>=-1e-8
    a=r['test'];c=a['coverage']
    rows,scores,coverage=deal(n,c['accepted'],c['seed'],pre)
    assert coverage==c
    g,logs=(pregame if pre else postgame)(rows,scores)
    assert json.loads(json.dumps(logs))==r['leaves']
    ev,_=evaluate(g,n,len(rows),{k:v['rows'] for k,v in p.items()})
    assert np.allclose(ev['gain'],a['audit']['gain'])
    return c,ev
def fmt(vals):return ' / '.join(f'{x:.4f}' for x in vals)
r=read('52.json')
assert r['source']==sha('study51.py')
c,ev=check(r,5,True)
assert r['leaves']['3open60/4C60/5R114/1C48/2C114/3C114/4C114']['layers']==[[255,[1,2,3,4,5]],[264,[2,3,4,5]]]
assert r['leaves']['3open60/4F/5R114/1F/2F/3F']['refund']==54
assert set(classes)==set.union(*(set(x['counts']) for x in c['seats']))
lines=['# 第五阶段离线验证','','## 5.1 宽范围与阻断','','每座从全部1326种物理组合独立抽取，权重 exp(α × (score−1))，α按座位列在 coverage.alpha，score 取 research47.py。重牌拒绝整组。所有位置和强度权重均为假设。各批次牌类计数和实际组合清单在 coverage.seats。','','## 5.2 五人翻前','','3/6、每人前注3，抽水连续3%封顶18，含翻前结束，边池按比例分摊。不计鱿鱼。1小盲、2大盲、3开60，4跟弃，5跟或加至114，1可弃或短全下48，2跟弃，3和已跟的4面对再加重新行动。未全下座位假设有足够筹码。此后发完公共牌，不再下注。按自身牌力分三档，分界0.42和0.65，加上已发生的公开动作。固定开池者仍可面对再加选择。','','训练2048组200轮，独立验证4096组。所有32个终局检查守恒。主池255边池264的分支中，1仅参加主池。再加无跟时退回54。',f"验证逐座实际组合数 {[s['physical'] for s in c['seats']]}。",f"训练偏离 {fmt(r['train']['audit']['gain'])}。验证偏离 {fmt(ev['gain'])}。",f"第4座跟注 {ev['reach']['3open60'][1]:.2%}，第5座再加注 {sum(x[1] for k,x in ev['reach'].items() if r['policy'][k]['seat']==5):.2%}。",'','## 5.3–5.4 三街联合优化','','每座翻前跟到6，前注另算，假设每人前注后180筹码。每街三个指定位置按顺序过牌或下注，之前其他人固定过牌，首笔下注后其余全跟。三街对应小/大下注12/24、18/36、24/48，中间位置用大尺寸，非每人可任选尺寸。每座至少有一次自主选择。信息集仅用已发生路径和截至本街逐街是否至少一对的比特序列，保留2/4/8档；样本空档等概率。训练512组80轮、独立验证1024组。','','|人数|验证每座类数范围|组合数范围|训练最大偏离|验证逐座偏离（筹码）|翻/转/河有下注率|','|---|---|---|---|---|---|']
summary={}
for n in range(3,10):
    r=read(f'54_{n}.json')
    assert r['source']==sha('study53.py') and r['sampling']==sha('study51.py')
    c,ev=check(r,n,False)
    assert len(r['leaves'])==64
    freq={};seats=[0.]*n
    for k,x in ev['reach'].items():
        street=k.split('/')[-1][0]
        seats[r['policy'][k]['seat']-1]+=sum(x)
        d=freq.setdefault(street,Counter())
        d[r['policy'][k]['moves'][1]]+=x[1]
    assert min(seats)>0 and all(0<sum(freq[s].values())<=1.000001 for s in 'FTR')
    summary[n]=dict(bets=freq,seat_expected_decisions=seats)
    def span(key):
        v=[s[key] for s in c['seats']]
        return f'{min(v)}–{max(v)}'
    lines.append(f"|{n}|{span('classes')}|{span('physical')}|{max(r['train']['audit']['gain']):.4f}|{fmt(ev['gain'])}|{fmt([sum(freq[s].values()) for s in 'FTR'])}|")
    # same observed prefix must give same information even when future board and opponents differ
    rows,scores,_=deal(n,24,99)
    altered=[(h,b[:3]+b[3:][::-1]) for h,b in rows]
    assert np.array_equal(postgame(rows,scores)[0][2],postgame(altered,scores[::-1])[0][2])
    for h,b in rows:
        for j in (3,4):
            unseen=next(x for x in DECK if x not in b and x not in h[0][1])
            assert info(h[0][1],b[:j])==info(h[0][1],(b[:j]+[unseen])[:j])
save('reach.json',summary)
lines+=['','偏离为在相同抽象内单独改变该座策略的收益，按座位顺序列出。验证样本内择优存在噪声，paired_se 不含择优偏差。未证明收敛。路径到达率见各文件 audit.reach，数值为相对根节点的两个行动概率。两棵树独立，未将翻前再加分支接入翻后。未覆盖任意私牌策略、任意下注尺寸或完整多人均衡。','在工程根目录运行 rerun5.cmd，复核已有结果用 python verify5.py。']
(root/'report.md').write_text('\n'.join(lines),'utf8')
print('OK',summary[9])

