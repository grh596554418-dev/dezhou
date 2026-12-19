from interactive5 import *
import gc
original=root/'interactive_7.json'
old=json.loads(original.read_bytes())
prior={k:v['rows'] for k,v in old['policy'].items()}
def fit():
    rows,s,c=deal(7,4096,62417)
    g,_=tree(rows,s)
    pi=learn(g,7,4096,50)
    missing=[]
    for k,m in pi.items():
        for i,row in enumerate(m):
            if not sum(row):
                missing.append([k,i]);m[i]=[.5,.5]
    ev,policy=evaluate(g,7,4096,pi)
    return pi,dict(coverage=c,policy=policy,train=ev,empty_rows=missing,iterations=50)
def check(seed,pi):
    rows,s,c=deal(7,2048,seed)
    g,_=tree(rows,s)
    return {name:evaluate(g,7,2048,p)[0] for name,p in [('old',prior),('new',pi)]}
pi,result=fit()
gc.collect()
old_empty=[]
def sparse(n,seed):
    rows,s,c=deal(7,n,seed)
    g,_=tree(rows,s)
    counts=Counter()
    def visit(z):
        if len(z)==2:return
        k,i,ids,L,m,ch=z
        counts.update('empty' if x==0 else 'under20' if x<20 else 'other' for x in np.bincount(ids,minlength=L))
        for child in ch:visit(child)
    visit(g)
    return counts
result.update(source=sha(__file__),original=sha(original),tree=sha('interactive5.py'),sparse=[sparse(320,52007),sparse(4096,62417)],comparisons={})
for seed in [62317,62318,62319,62517,62518,62519]:
    z=check(seed,pi)
    result['comparisons'][seed]=z
    print(seed,[(max(x['gain']),x['gain'][6]) for x in z.values()],flush=True)
save('seven.json',result)
lines=['# 七人交互版追加验证','','原策略保留。固定原树和50轮，训练从320组换成独立种子62417的4096组。空行等概率。623系列为既有复核批，625系列为新增留出，每批2048组。偏离为筹码。','','|种子|原7号|新7号|原最大|新最大|新最大座位|','|---|---|---|---|---|---|']
for seed,z in result['comparisons'].items():
    a,b=[x['gain'] for x in z.values()]
    lines.append(f"|{seed}|{a[6]:.4f}|{b[6]:.4f}|{max(a):.4f}|{max(b):.4f}|{b.index(max(b))+1}|")
lines+=['',f"策略表行计数（按机会样本，不乘行动到达概率）旧/新 {list(map(dict,result['sparse']))}。empty 为空，under20 为1到19组。重复路径共享同批数据，计数不是独立手数。", '仍限于指定下注者和单防守者。最大偏离对有限样本择优敏感，未证明收敛。']
(root/'seven.md').write_text('\n'.join(lines),'utf8')

