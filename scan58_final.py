from tier58_final import *
from pathlib import Path
import re
orig=BASE/'poker_rebuilt.sqlite'
folder=Path('C:/Users/Administrator/Desktop/111/poker_recorder/sessions/20261201_014206')
# manual observations: hand -> earliest event sequence -> raw event frame, gross, paid records released now
evidence={3:{3:(15,36,{1:3,2:6}),6:(16,42,{5:6}),9:(17,108,{6:6,7:60}),12:(18,108,{})},
          4:{3:(22,36,{1:3,2:6}),4:(23,42,{3:6}),5:(24,42,{}),6:(25,42,{})}}
rings={3:[6,5,4,7,2,9,1,3,8],4:[5,4,7,2,9,1,3,8,6]}
# Remaining after forced payments, read at opening. A masked plate stays unknown.
opening={3:[1209,1362,1681,1232,3923,None,2124,6465,1641],4:[1356,1672,1229,None,1134,2219,6462,1638,1206]}
def addon(h,rr,events,old,es):
    i=h['id'];ring=rings[i]
    assert old.execute('select count(*) from hands where hand_id=?',[h['external_key']]).fetchone()[0]==1
    d=json.loads(h['raw_json'])['hand']
    assert folder.name in d['notes'] and not sourcecut(h)
    assert [next(v['observed_name'] for v in rr if v['ordinal']==s) for s in ring]==(['顺风顺水顺','我爱你保险','咕咕鸡鸡咕','3kiiit','38D的捏捏','人民选举代','提里咖啡好','Ucguvuvjw','GG水上'] if i==3 else ['我爱你保险','咕咕鸡鸡咕','3kiiit','38D的捏捏','人民选举代','提里咖啡好','Ucguvuvjw','GG水上','顺风顺水顺'])
    amounts={};recs=[];st=opening[i].copy()
    for cut,(idx,gross,pay) in evidence[i].items():
        entry=es[idx];file=folder/'event_frames'/f'event_{idx:05}.png'
        if idx==16:st[5]=1197
        if idx==23:st[3]=3914
        assert entry['pot']==gross
        for seq,v in pay.items():
            e=events[seq-1]
            row=old.execute('select amount,is_inferred,action from actions where hand_id=? and record_order=?',(h['external_key'],seq)).fetchone()
            assert seq<cut and int(e['raw_amount'])==v==row[0] and not row[1] and row[2]==e['kind']
            amounts[seq]=v
        assert sum(amounts.values())+27==gross
        assert events[cut-1]['roster_ordinal']==(2 if cut==12 else ring[(cut-1)%9])
        recs.append(dict(cut=cut,frame=idx,seconds=entry['t'],path=str(file),sha=sha(file),gross=gross,amounts=amounts.copy(),after_posts=st.copy(),ring=ring))
    return recs
def patchpoint(x,h,rr,events,recs):
    use=[z for z in recs if z['cut']<=x['seq']]
    if not use:return x
    z=use[-1];i=h['id'];r=z['ring']
    hh=dict(h,button_seat=None);roster=[]
    for a in rr:
        j=r.index(a['ordinal']);stack=z['after_posts'][j]
        roster.append(dict(a,seat=None,position=(POS[-2:]+POS[:-2])[j],dealt=1,stack_start=stack+3+[3,6,0,0,0,0,0,0,0][j] if stack else None))
    ev=[]
    for e in events:
        if e['seq']>x['seq']:break
        y=dict(e)
        if e['seq'] in z['amounts']:
            y.update(amount=z['amounts'][e['seq']],amount_semantics='raise_to' if e['kind']=='raise' else 'incremental')
        ev.append(y)
    new=list(points(hh,roster,ev))[-1]
    new.update(ring=r,evidence=z['frame'])
    if new['street']=='preflop':
        # owners by roster ordinal, hidden avatar at 15 stays unknown.
        new['squid']=dict(owners={str(a):('present' if a in (1,2,4,5,8) else None if a==9 and z['frame']==15 else 'absent') for a in r},remaining=3)
    return new
def add(c,x,result):
    c[result['level']]+=1;c['points']+=1
    for k in result['math']:
        if k!='basis':c[k]+=1
    if result.get('abstract',{}).get('spr') is not None:c['spr']+=1
    if result.get('public_only'):c['public_only']+=1
    if result.get('abstract',{}).get('squid'):c['fish_state']+=1
def main():
    out.mkdir(exist_ok=True)
    nodes=index();d=json.loads((dest/'summary.json').read_bytes())
    assert sha(src)==d['before'] and sha(DB)==d['index_sha']
    es={e['index']:e for e in map(json.loads,(folder/'events.jsonl').read_bytes().splitlines())}
    stats={};overlay={};counts=Counter();trans=Counter()
    with closing(ro(src)) as db,closing(ro(orig)) as old,gzip.open(out/'history.jsonl.gz','wt',encoding='utf8') as log:
        assert sha(orig)==db.execute('select sha256 from sources where id=1').fetchone()[0]
        for h in db.execute('select h.*,s.locator,s.sha256 from hands h join sources s on s.id=h.source_id order by h.id'):
            i=h['id'];meta=d['hands'][str(i)]
            assert meta['fingerprint']==h['content_hash'] and ('holdout' in meta['group'])==sourcecut(h)
            g=meta['group'];counts[g]+=1
            rr=list(db.execute('select ordinal,seat,observed_name,position,dealt,stack_start from roster where hand_id=? order by ordinal',[i]))
            ev=list(db.execute('select * from events where hand_id=? order by seq',[i]))
            if i in evidence:overlay[i]=addon(h,rr,ev,old,es)
            for x in points(h,rr,ev):
                x['ring']=order(rr,h)
                for tag,y in [('before',x),('after',patchpoint(x,h,rr,ev,overlay[i]) if i in overlay else x)]:
                    y['ante']=3 if g.endswith('36') else None
                    y['live']=[o for o in y['ring'] if o not in {z[1] for z in y['events'] if z[3]=='fold'}]
                    res=classify(y,nodes)
                    add(stats.setdefault(g+'_'+tag,Counter()),y,res)
                    if tag=='before':prior=res['level']
                    else:trans[prior+'->'+res['level']]+=1
                    log.write(dump(dict(hand=i,seq=x['seq'],group=g,stage=tag,result=res))+'\n')
    assert sum(counts.values())==215 and sum(trans.values())==3886
    logs={}
    with gzip.open(out/'recordings.jsonl.gz','wt',encoding='utf8') as log:
        for code in 'ab':
            file=next(R.glob('*full_v47_final_'+code+'/panel.p2g54.jsonl'))
            logs[code]=sha(file)
            windows=json.loads((R/'v47_final_a_v47_final_b_window_audit.json').read_bytes())[code.upper()]['per_window']
            recs={}
            for j in map(json.loads,file.read_bytes().splitlines()):
                if j.get('ledger_status')!='READY':continue
                try:y=snapshot(j)
                except (ValueError,KeyError,TypeError,RuntimeError):continue
                recs[y['frame']]=y
            for row in windows:
                w=row['window'];y=next((recs[j] for j in range(w['start'],w['end']+1) if j in recs),None)
                res=classify(y,nodes) if y else dict(level='L4',math={},reasons=['no_bound_snapshot'])
                add(stats.setdefault(code,Counter()),y,res)
                log.write(dump(dict(session=code,start=w['start'],frame=y['frame'] if y else None,result=res))+'\n')
    assert sha(src)==d['before'] and sha(DB)==d['index_sha']
    (out/'overlay.json').write_text(dump(dict(legacy=sha(orig),events=sha(folder/'events.jsonl'),manual=overlay)),'utf8')
    (out/'coverage.json').write_text(dump(dict(counts=counts,stats=stats,changes=trans,logs=logs,history=d['before'],index=d['index_sha'])),'utf8')
    print(stats,trans)
if __name__=='__main__':main()
