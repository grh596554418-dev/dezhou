from position6 import *
from verify_raise6 import tests
tests()
read=lambda p:json.loads(p.read_bytes())
fmt=lambda pair:'%.3f±%.3f'%tuple(pair)
report=['# 人数与位置离线适配','','前注3、3/6、抽水3%封顶18，沿用上一版合成宽范围和加注树。旧五方案只对跟弃扩展到再加注节点，不主动加注。全桌回填旧方案后对所有留出逐手逐座复现旧引擎EV，回填上一版也逐手一致。','','每人数训练768手选每座8套候选中平均增益最高者。独立1536手增益超过1.645倍配对标准误且训练增益为正才替换。最终3072手仅评估。每座位置按小盲到庄位编号。以下为每手筹码均差±标准误。','','## 首座归因','','从旧全桌出发，先换首座的效果与先换其他人的效果可能不同。全桌差减去固定新对手时的首座差，得到仅换其他人的均值（首座固定旧方案）。两组效应含交互，不可重复相加。','','|人数|上一版全桌减旧全桌|只换首座，旧对手|只换首座，上一版对手|只换其他人，旧首座|','|---|---|---|---|---|']
other=[];detail=[]
for n in [6,5,8,3,4,7,9]:
    path=out/f'lock{n}.json';l=read(path);d=read(out/f'{n}.json')
    assert sha(path)==d['lock'] and len(set(d['seeds']))==3 and sha('position6.py')==d['code']
    s=d['seats'][0];a=d['base_vs_legacy'];b=s['raise_vs_wide_with_raise_others']
    report.append(f"|{n}|{fmt(a)}|{fmt(s['raise_vs_wide_with_wide_others'])}|{fmt(b)}|{a[0]-b[0]:.3f}|")
    gain=0;passed=[]
    for i,row in enumerate(d['seats']):
        r=l['selection'][i];x,e=r['select']
        assert r['accepted']==(x>1.645*e and r['train'][r['idx']][0]>0)
        if r['accepted']:passed.append(i+1)
        else:assert row['single']==[0.,0.] and l['base'][i]==l['policy'][i]
        gain=max(gain,*[z[0] for z in row['stress']])
        detail.append(f"|{n}|{i+1}|{fmt(row['single'])}|{fmt(row['joint'])}|")
    k=d['new_counts'][0];assert k[1]==sum(k[2:5]) and min(k[2:5])>0
    other.append(f"|{n}|{passed}|{fmt(s['single'])}|{fmt(s['joint'])}|{k[1]}|{k[2]}/{k[3]}/{k[4]}|{gain:.3f}|")
    print(n,passed,[fmt(d['seats'][i-1]['single']) for i in passed],fmt(s['joint']),round(gain,2))
report+=['','## 新适配减上一版','','|人数|替换座位|首座单换|首座全桌切换|过牌后机会|弃/跟/加|最大压力偏离|','|---|---|---|---|---|---|---|']+other+['','压力为固定新对手，单座改成上一版、旧方案或第12、16、17号压力参数（从0编号）的最大收益，含择优噪声。未收敛，不代表全策略最佳响应。5人和8人未通过替换条件，保留原参数。无鱿鱼项。','','## 逐座配对差','','|人数|座位|单座替换|全桌切换|','|---|---|---|---|']+detail
(out/'report.md').write_text('\n'.join(report),'utf8')
