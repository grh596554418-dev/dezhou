"""Offline prefix coverage, never connects to any trainer or panel."""
import sqlite3,json,gzip,hashlib,sys
from collections import Counter
from contextlib import closing
from research56 import BASE,R,DB,dump,key
from poker_ai_pro.history.response_models import training_allowed
from poker_ai_pro.g54.poker_math.cards import validate_cards
src=BASE/'poker_ai_pro_history.sqlite';dest=R/'phase57'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ro(p):
    c=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
    c.execute('pragma query_only=ON');c.row_factory=sqlite3.Row
    return c
def sourcecut(h):
    label=h['locator'].split('#')[-1]
    return h['external_key'].startswith(('vid_1205','vid_1204')) or not training_allowed(dict(source_label=label,source_sha256=h['sha256']))
ST=['preflop','flop','turn','river']
POS=['UTG','UTG1','MP','LJ','HJ','CO','BTN','SB','BB']
def order(roster,h):
    if not all(p['dealt']==1 for p in roster):return []
    seats={p['seat']:p['ordinal'] for p in roster}
    if None not in seats and len(seats)==len(roster) and h['button_seat'] in seats:
        d=h['button_seat']
        return [seats[s] for s in sorted(seats,key=lambda s:(d-s-1)%9)]
    pos={'D':'BTN','UTG+1':'UTG1','UTG+2':'MP'}
    names={pos.get(p['position'],p['position']):p['ordinal'] for p in roster}
    if len(names)==len(roster) and all(k in POS for k in names) and {'SB','BB','BTN'}<=names.keys():
        return [names[k] for k in POS[-2:]+POS[:-2] if k in names]
    return []
def points(h,rr,events):
    ring=order(rr,h);n=len(ring) or None
    labels=dict(zip(ring[2:]+ring[:2],POS)) if n==9 else {}
    stacks=[next(p['stack_start'] for p in rr if p['ordinal']==o) for o in ring]
    if not n or None in stacks:stacks=None
    ante=3 if (h['sb'],h['bb'],h['mode'])==(3,6,'classic_squid') else None
    paid=0;cur={};fold=set();prefix=[];seen=[];inferred=False
    street=0;sequence=True;posts=[];allin=set()
    for e in events:
        j=ST.index(e['street'])
        if j!=street:
            if j!=street+1:sequence=False
            street=j;cur={}
        i=e['roster_ordinal'];kind=e['kind'];a=e['amount']
        if kind not in ('blind','post','refund'):
            cnt=[0,3,4,5][j]
            board=(h['board_raw'] or '').split(',')[:cnt]
            try:
                if len(board)!=cnt:raise ValueError()
                validate_cards(board)
            except ValueError:board=None
            actor=ring.index(i)+1 if i in ring else None
            if i in fold or i in allin:sequence=False
            blockers=[]
            if not n:blockers.append('dealt_unknown')
            if not actor:blockers.append('order_unknown')
            if not sequence:blockers.append('prefix_conflict')
            if inferred:blockers.append('inferred_history')
            if paid is None:blockers.append('amount_semantics_missing')
            if board is None:blockers.append('board_missing')
            if not stacks:blockers.append('stacks_unknown')
            if len(posts)!=2 or any(v is None for _,v in posts):blockers.append('forced_posts')
            pot=n*ante+paid if n and ante and paid is not None else None
            yield dict(hand=h['id'],seq=e['seq'],ordinal=i,street=ST[j],board=board,actor=actor,position=labels.get(i),active=n-len(fold) if n else None,dealt=n,stacks=stacks,paid=paid,pot_assuming_ante=pot,blinds=[h['sb'],h['bb']],game=h['mode'],prefix=prefix.copy(),events=seen.copy(),blind_posts=posts.copy(),blockers=blockers,private_cards=None)
        raw=json.loads(e['raw_json'])
        inferred|=e['provenance']=='inferred' or str(raw.get('is_inferred'))=='1'
        if kind=='blind':
            posts.append([i,a])
            if ring and len(posts)<=2 and (ring[len(posts)-1]!=i or (a is not None and a!=[h['sb'],h['bb']][len(posts)-1])):sequence=False
        if i is None or (ring and i not in ring):sequence=False
        prev=cur.get(i,0)
        if kind=='fold':fold.add(i)
        if kind=='allin':allin.add(i)
        if kind in ('fold','check'):delta=0
        elif a is None:delta=None
        elif kind=='refund':delta=-abs(a)
        elif e['amount_semantics']=='raise_to':delta=a-prev
        elif e['amount_semantics']=='incremental' or kind=='blind':delta=a
        else:delta=None
        if delta is None or paid is None:paid=None
        else:
            if delta<0 and kind!='refund':sequence=False
            cur[i]=prev+delta;paid+=delta
        if kind not in ('blind','post','refund'):
            prefix.append([ST[j],labels.get(i),kind,0 if kind=='fold' else cur.get(i) if paid is not None else None])
        seen.append([e['seq'],i,ST[j],kind,a,e['amount_semantics']])
def expected(k):
    p=k['prefix']
    if isinstance(p,list):
        hi=6;r=[]
        for pos,z in p:
            r.append(['preflop',pos,'fold' if z==0 else 'raise' if z>hi else 'call',z]);hi=max(hi,z)
        return r
    if p=='3open60':return [['preflop',None,'raise',60]]
    if p in ('all_limp6','limp6_SBbet12'):
        n=k['active'];names=POS if n==9 else [None]*n
        return [['preflop',x,'check' if j==n-1 else 'call',6] for j,x in enumerate(names)]+([['flop','SB','bet',12]] if p!='all_limp6' else [])
    return None
def compare(x,k):
    # No action at seq, resolution, observed showdown or model digest is consulted.
    a=k['actor'];r=k['rules']
    fields=dict(blinds=(x['blinds'],[r['sb'],r['bb']]),street=(x['street'],k['street']),game=(x['game'],k['game'].replace('-','_')),dealt=(x['dealt'],k['dealt']),active=(x['active'],k['active']),actor=(x['position'] if isinstance(a,str) else x['actor'],a),pot=(x['pot_assuming_ante'],k['pot']),board=(x['board'],k['board'] if isinstance(k['board'],list) else None))
    target=k['stack_before_ante']
    if isinstance(target,int):target=[target]*k['dealt']
    fields['stacks']=(x['stacks'],target if isinstance(target,list) and all(isinstance(z,int) for z in target) else None)
    pr=expected(k)
    # six folded players in 9-dealt / 3-active studies have no specified fold order.
    fields['prefix']=(x['prefix'],pr if k['street']=='preflop' or k['active']==k['dealt'] else None)
    status={f:'?' if u is None or v is None else '=' if u==v else '!' for f,(u,v) in fields.items()}
    if k['game']=='chip_only' and x['game']=='standard':status['game']='='
    if x['street']=='flop' and x['active']==k['active'] and k['active']==k['dealt'] and x['dealt']!=9:
        if x['actor'] and pr and all(z[1] is None for z in pr):
            status['prefix']='?' # no unambiguous normalized position labels
    return status
def matches(x,k,s):
    # physical and research conditions must be independently known
    if any(f in x for f in ('future','showdown','result','river_cards')):return False
    if x.get('private_source')!='at_decision':return False
    try:
        if len(x['private_cards'])!=2:return False
        validate_cards(x['private_cards']+x['board'])
    except (ValueError,TypeError,KeyError):return False
    if not x.get('actor'):return False
    if x.get('order')!=k['order'] or not x.get('forced_verified'):return False
    if any(e[0]>=x['seq'] for e in x['events']):return False
    physical=all(v=='=' for v in s.values()) and not x['blockers']
    return physical and x.get('confirmed_rules')==k['rules'] and all(x.get(f)==k[f] for f in ['tree','range_model','utility']) and x.get('private_cards') is not None
def run():
    dest.mkdir(parents=True,exist_ok=True)
    before=sha(src);idx=sha(DB)
    with closing(ro(DB)) as c:
        nodes=[(r['id'],r['status'],json.loads(r['conditions'])) for r in c.execute('select * from study order by id')]
    meta=[dict(id=i,status=t,conditions=k) for i,t,k in nodes]
    catalog={};seen=set();counts={};examples={}
    with closing(ro(src)) as c,gzip.open(dest/'points.jsonl.gz','wt',encoding='utf8') as log:
        c.execute('begin')
        sources=[dict(v) for v in c.execute('select id,locator,sha256 from sources where id in (select source_id from hands)')]
        for h in c.execute('select h.*,s.locator,s.sha256 from hands h join sources s on s.id=h.source_id order by h.id'):
            group='holdout' if sourcecut(h) else 'main'
            target=(h['sb'],h['bb'],h['mode'])==(3,6,'classic_squid')
            g=group+('_36' if target else '_other')
            C=counts.setdefault(g,Counter());C['hands']+=1
            row=dict(group=g,source=h['source_id'],sha=h['sha256'],key=h['external_key'],fingerprint=h['content_hash'])
            catalog[h['id']]=row
            sig={('content',h['content_hash']),('id',h['external_key'])}
            if h['dedup_key']:sig.add(('dedup',h['dedup_key']))
            if seen&sig or h['review_status']!='verified':C['excluded']+=1;continue
            seen.update(sig)
            rr=list(c.execute('select ordinal,seat,position,dealt,stack_start from roster where hand_id=? order by ordinal',(h['id'],)))
            events=c.execute('select * from events where hand_id=? order by seq',(h['id'],))
            row['ring']=order(rr,h);row['points']=0
            for x in points(h,rr,events):
                C['points']+=1;row['points']+=1
                C.update(x['blockers']);C[x['street']]+=1
                if x['pot_assuming_ante'] is not None:C['priced']+=1
                if not x['blockers']:C['public_complete']+=1
                tests=[];partial=[];exact=[];compatible=False;contrast=False
                for i,t,k in nodes:
                    if k['street']!=x['street']:tests.append('-');continue
                    s=compare(x,k);tests.append(''.join(s.values()))
                    if all(s[f]=='=' for f in ['blinds','street','active','dealt','actor']):compatible=True
                    if s['game']=='!' and s['blinds']=='=':contrast=True
                    if t=='research' and matches(x,k,s):exact.append(i)
                    if all(s[f]=='=' for f in ['blinds','street','active','dealt','actor','pot','prefix']) and set(x['blockers'])<={'stacks_unknown'}:partial.append(i)
                for name in ['blinds','active','dealt','actor','pot','prefix','stacks','board','game']:
                    C['any_'+name]+=any(z!='-' and z[list(s).index(name)]=='=' for z in tests)
                C['same_seat_context']+=compatible;C['has_conflicting_game']+=contrast
                C['exact']+=bool(exact);C['partial']+=bool(partial)
                if set(tests)=={'-'}:C['no_street_root']+=1
                if partial and g not in examples:examples[g]=dict(point=x,nodes=partial)
                log.write(dump(dict(group=g,point=x,tests=tests,partial=partial,exact=exact))+'\n')
    assert before==sha(src) and idx==sha(DB)
    result=dict(before=before,after=sha(src),index_sha=idx,script=sha(BASE/'replay57.py'),counts=counts,examples=examples,hands=catalog,nodes=meta,fields=list(s),rules_assumption='3/6 classic ante 3; no per-hand certification of rake, settlement, ranges, actor cards or tree',source_rows=sources)
    (dest/'summary.json').write_text(dump(result),'utf8')
    print(counts)
if __name__=='__main__':run()


