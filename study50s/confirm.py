"""Recheck selected cases with fresh deals. Freeze the same alternative selected in audit."""
from audit import here,s,score,np,json
def main():
    records=json.loads((here/'audit.json').read_bytes())['cases']
    cases=[(k,r) for k,r in enumerate(records) if r['delta']>1.96*r['se']]
    items={t['id']:t for t in json.loads((s.ROOT/'poker_ai_pro_reports/requests49.json').read_bytes())['requests']}
    targets=[]
    first=s.deal(2048,6011)
    for k,r in cases:
        item=items[r['id']]
        result=json.loads((here/'results'/(r['id']+'.json')).read_bytes())['result']
        U=score(item,result,first,71000+k*2)
        picks=np.array([U[first[1][:,0]==i].mean(0).argmax() for i in range(s.K)])
        targets.append((item,result,picks,[]))
    for j in range(8):
        batch=s.deal(2048,9000+j)
        for k,(item,result,picks,samples) in enumerate(targets):
            diff=score(item,result,batch,82000+100*j+k)
            samples.extend(diff[np.arange(len(diff)),picks[batch[1][:,0]]])
    rows=[]
    for item,result,picks,x in targets:
        delta=float(np.mean(x));se=float(np.std(x,ddof=1)/np.sqrt(len(x)))
        rows.append(dict(id=item['id'],delta=delta,se=se,n=len(x),lower_3se=delta-3*se))
        print(round(delta,3),round(se,3))
    (here/'confirm.json').write_bytes(s.encode(dict(formal=False,results=rows)))
if __name__=='__main__':main()
