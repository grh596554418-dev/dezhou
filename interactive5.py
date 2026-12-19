"""Interactive companion to study53. Check, choice of two sizes, rotating defender."""
from study53 import *
def tree(rows,scores):
    n=scores.shape[1];logs={}
    ids={(t,i):np.array([info(h[i][1],b[:3+t]) for h,b in rows]) for t in range(3) for i in range(n)}
    def street(t,path,paid,live):
        if t==3 or len(live)==1:
            logs[path]={}
            return leaf(scores,paid,live,logs[path])
        a=sorted(live)
        start=min((n-3)*t//2,max(0,len(a)-3))
        x,y=a[start:start+2]
        defender=a[start+2] if len(a)>2 else None
        amt=[12,18,24][t]
        base=path+'/'+('FTR'[t])
        def node(i,key,names,children):
            return key,i,ids[t,i],2**(1+t),names,children
        def bet(i,b,label):
            d=defender if defender is not None else (x if i==y else y)
            key=base+label+f'B{i+1}_{b}_D{d+1}'
            def respond(call):
                active=[j for j in live if call or j!=d]
                # Uncalled HU bet is returned. All other active players match once.
                final=[v+b if j in active and len(active)>1 else v for j,v in enumerate(paid)]
                assert max(final)<=180
                return street(t+1,key+('C' if call else 'F'),final,active)
            return node(d,key,['fold','call'],[respond(False),respond(True)])
        other=node(y,base+f'X{x+1}Y{y+1}',['check','bet'+str(amt)],
                   [street(t+1,base+'XX',paid,live),bet(y,amt,'X')])
        size=node(x,base+f'S{x+1}',['bet'+str(amt),'bet'+str(2*amt)],
                  [bet(x,amt,''),bet(x,2*amt,'')])
        return node(x,base+str(x+1),['check','choose_size'],[other,size])
    return street(0,'limp6',[6]*n,list(range(n))),logs
def main():
    for n in range(3,10):
        r=solve(n,tree,False,320,50)
        save(f'interactive_{n}.json',dict(source=sha(__file__),sampling=sha('study51.py'),info=sha('study53.py'),engine=sha('hidden410.py'),**r))
        print(n,len(r['leaves']),max(r['test']['audit']['gain']),flush=True)
if __name__=='__main__':main()


