from study51 import *
def info(hand,board):
    # Perfect recall of abstract strength: one bit for each street so far.
    if len(board) not in (3,4,5):raise ValueError('street')
    k=0
    for j in range(3,len(board)+1):
        k=k*2+int(mask_rank(list(hand)+board[:j])[0]>=1)
    return k
def trio(n,t):
    start=(n-3)*t//2
    return list(range(start,start+3))
def postgame(rows,scores):
    n=scores.shape[1];log={}
    ids={(t,i):np.array([info(h[i][1],b[:3+t]) for h,b in rows]) for t in range(3) for i in trio(n,t)}
    def street(t,path,paid):
        if t==3:
            log[path]={}
            return leaf(scores,[paid]*n,list(range(n)),log[path])
        actors=trio(n,t)
        def ask(j,path):
            if j==3:return street(t+1,path,paid)
            i=actors[j];amount=(12,18,24)[t]*(2 if j==1 else 1)
            assert paid+amount<=180
            key=path+'/'+('FTR'[t])+str(i+1)
            return key,i,ids[t,i],2**(t+1),['check','bet'+str(amount)],[
                 ask(j+1,key+'X'),street(t+1,key+'B'+str(amount)+'_all_call',paid+amount)]
        return ask(0,path)
    return street(0,'limp6',6),log
if __name__=='__main__':
    for n in range(3,10):
        r=solve(n,postgame,False,512,80)
        save(f'54_{n}.json',dict(source=sha(__file__),sampling=sha('study51.py'),engine=sha('hidden410.py'),actors=[[i+1 for i in trio(n,t)] for t in range(3)],**r))
        print(n,len(r['policy']),r['test']['audit']['gain'],flush=True)

