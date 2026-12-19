"""Fixed deal, public hypothetical holdings, sequential flop response subgames."""
from offline_street_study import holes,flop,DECK,mask_rank,validate_cards
from research47 import out
import itertools,json,random,hashlib
import numpy as np

def tables(n):
    hands=[[s[:2],s[2:]] for s in holes[:n]]
    known=validate_cards(flop+sum(hands,[]))
    deck=[c for c in DECK if c not in known]
    runouts=list(itertools.combinations(deck,2))
    ranks=[]
    for b in runouts:
        scores=[mask_rank(flop+list(b)+h) for h in hands]
        ranks.append([sorted(scores).index(v) for v in scores])
    ranks=np.asarray(ranks)
    seeds=[4800+n,5800+n]
    subsets=[random.Random(seed).choices(range(len(ranks)),k=512) for seed in seeds]+[list(range(len(ranks)))]
    net=lambda p:p-min(.03*p,18)
    sizes=[12,24]
    mask=list(itertools.product((0,1),repeat=n-1))
    mat=np.zeros((3,2,len(mask),n));check=[]
    for i,bits in enumerate(mask):
        live=np.array((1,)+bits)
        score=np.where(live,ranks,-1)
        wins=score==score.max(1,keepdims=True)
        shares=wins/wins.sum(1,keepdims=True)
        for j,ix in enumerate(subsets):
            eq=shares[ix].mean(0)
            if all(bits):check.append(eq*net(9*n))
            for z,bet in enumerate(sizes):
                paid=live*bet if any(bits) else live*0
                gross=9*n+paid.sum()
                mat[j,z,i]=eq*net(gross)-paid
                assert abs(mat[j,z,i].sum()+min(.03*gross,18)-9*n)<1e-8
    return mat,np.array(check),seeds,len(runouts)

def solve(mat,check):
    policy={};path=[]
    def visit(z,bits):
        if len(bits)==mat.shape[-1]-1:return int(bits,2)
        s=1+len(bits)
        f,c=[visit(z,bits+x) for x in '01']
        y=int(mat[z,c,s]>mat[z,f,s])
        policy[str(z)+':'+bits]=y
        return (f,c)[y]
    path=[visit(z,'') for z in range(2)]
    action=int(np.argmax([check[0]]+[mat[z,i,0] for z,i in enumerate(path)]))
    return dict(policy=policy,path=path,action=action)
def verify(mat,check,sol):
    n=mat.shape[-1]
    branches=[]
    for z in range(2):
        def follow(prefix):
            while len(prefix)<n-1:prefix+=str(sol['policy'][str(z)+':'+prefix])
            return int(prefix,2)
        i=follow('')
        assert i==sol['path'][z]
        gains=[];worst=[]
        for s in range(1,n):
            delta=[]
            for prior in itertools.product('01',repeat=s-1):
                b=''.join(prior)
                options=[mat[z,follow(b+x),s] for x in '01']
                delta.append(float(max(options)-mat[z,follow(b),s]))
            gains.append(delta[i>>(n-s)])
            worst.append(max(delta))
        branches.append(dict(response=format(i,'0%db'%(n-1)),ev=mat[z,i].tolist(),gain=gains,all_prefix_gain=worst))
    first=[check[0]]+[b['ev'][0] for b in branches]
    return dict(first=first,gain=max(first)-first[sol['action']],branches=branches)
def main():
    out.mkdir(exist_ok=True,parents=True)
    result=dict(source=hashlib.sha256(open(__file__,'rb').read()).hexdigest(),cards=holes,flop=flop,actions=['check','bet12','bet24'],rules='3/6 ante3 all limp, 3% capped18 continuous incl folds, checkdown; 1=call,0=fold; columns SB BB then clockwise',cases={})
    for n in range(5,10):
        mat,check,seeds,count=tables(n)
        file=out/f'n{n}.npz'
        np.savez_compressed(file,values=mat,check=check)
        entry=dict(matrix_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),seeds=seeds,boards=count)
        for name,j in [('sample',0),('exact',2)]:
            sol=solve(mat[j],check[j])
            sol['evaluation']=[verify(mat[t],check[t],sol) for t in range(3)]
            ev=sol['evaluation'][j]
            assert ev['gain']<1e-9 and all(max(b['all_prefix_gain'])<1e-9 for b in ev['branches'])
            entry[name]=sol
        result['cases'][n]=entry
        print(n,count,entry['exact']['action'],[b['response'] for b in ev['branches']])
    (out/'multi.json').write_text(json.dumps(result,indent=2),'utf8')
if __name__=='__main__':main()

