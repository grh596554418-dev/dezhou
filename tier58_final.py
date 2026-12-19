"""Offline coverage. A public analogue never supplies an action."""
from replay57 import *
from offline_node_audit import key_for
from wide_features import describe
from poker_ai_pro.g54.poker_math.hand_masks import mask_rank
from poker_ai_pro.g54.poker_math.cards import DECK
from itertools import combinations
from functools import lru_cache
out=R/'phase58'
def index():
    with closing(ro(DB)) as c:
        return [(i,json.loads(k)) for i,k in c.execute("select id,conditions from study where status='research' order by id")]
def snapshot(record):
    k=key_for(record);snap=record['input_snapshot'];r=snap['replay']
    order=k['rules']['clockwise_dealt_seats']
    sb=next(e['seat'] for e in k['prefix'] if e['kind']=='blind')
    ix=order.index(sb);ring=order[ix:]+order[:ix]
    actor=ring.index(k['actor'])+1
    names=dict(zip(ring[2:]+ring[:2],POS)) if len(ring)==9 else {}
    events=[];prefix=[];cum=Counter()
    for e in k['prefix']:
        kind=e['kind'];i=e['seat'];s=e['street'];a=e['amount']
        if kind=='ante':continue
        events.append([len(events)+1,i,s,kind,a,e['semantics']])
        cum[s,i]=a if e['semantics']=='raise_to' else cum[s,i]+a
        if kind not in ('blind','post'):prefix.append([s,names.get(i),kind,0 if kind=='fold' else cum[s,i]])
    return dict(hand=r['hand_id'],seq=len(events)+1,frame=r['frame'],actor=actor,position=names.get(k['actor'],k['position']),ordinal=k['actor'],active=len(k['active']),dealt=len(k['dealt']),street=k['street'],board=k['board'],events=events,prefix=prefix,game=k['game'].replace('-','_'),blinds=k['blinds'],pot_assuming_ante=k['pot'],stacks=[k['starting_stacks'][str(i)] for i in ring],blockers=[],private_cards=snap['state']['hero_cards'],private_source='at_decision',legal=k['legal'],remaining=k['remaining'],live=k['active'],squid=k['squid'],ante=k['ante'])
@lru_cache(None)
def equity(hero,board):
    ranks=mask_rank(hero+board);wins=0;total=0
    for opp in combinations([c for c in DECK if c not in board+hero],2):
        q=mask_rank(opp+board);wins+=int(ranks>q)+.5*(q==ranks);total+=1
    return wins/total
def sizes(prefix,n,ante=3):
    # Total-to amounts on each street. Rebuild pot before each action.
    if n!=9 or prefix is None:return None
    cur=Counter({('preflop','SB'):3,('preflop','BB'):6})
    pot=ante*n+9;out=[]
    for st,pos,kind,target in prefix:
        if pos not in POS or target is None:return None
        cost=0 if kind in ('check','fold') else target-cur[st,pos]
        if cost<0:return None
        out.append(((st,pos,kind),cost/pot))
        pot+=cost;cur[st,pos]+=cost
    return out,pot

def distance(x,k):
    a=sizes(x['prefix'],x['dealt']);b=sizes(expected(k),k['dealt'])
    if not a or not b or a[1]!=x['pot_assuming_ante'] or b[1]!=k['pot']:return None
    if [z[0] for z in a[0]]!=[z[0] for z in b[0]]:return None
    ratios=[abs(i[1]-j[1]) for i,j in zip(a[0],b[0])]
    stack=k['stack_before_ante'];actual=x['stacks']
    if not isinstance(stack,int) or not actual or len(actual)!=9 or not all(isinstance(v,int) and v>0 for v in actual):return None
    delta=max(abs(v-stack)/stack for v in actual)
    pot=abs(a[1]/b[1]-1)
    spr=max(abs(v/a[1]/(stack/b[1])-1) for v in actual)
    if max(ratios,default=0)>.10 or pot>.10 or delta>.15 or spr>.15:return None
    return dict(size_gap=max(ratios,default=0),pot_relative=pot,depth_relative=delta,stack_pot_relative=spr)

def classify(point,index):
    x=point;bb=x['blinds'][1];p=x['pot_assuming_ante'];street=x['street'];i=x['ordinal'];hero=x.get('private_cards');b=x['board']
    blocked=set(x['blockers'])-{'stacks_unknown'}
    if any(e[0]>=x['seq'] or ST.index(e[2])>ST.index(street) for e in x['events']) or any(k in x for k in ['future','showdown','result','river_cards']):blocked.add('future')
    if b is None or len(b)!=[0,3,4,5][ST.index(street)]:blocked.add('board')
    if x.get('private_source')!='at_decision':hero=None
    if 'future' in blocked:return dict(level='L4',reasons=['future'],math={},exact=[],similar=[])
    stack=x.get('remaining');paid=Counter();cur=Counter();high=0;route=[];prior=0
    for seq,j,s,kind,a,sem in x['events']:
        if kind in ('fold','check'):continue
        if a is None or (sem not in ('incremental','raise_to') and kind!='blind'):
            blocked.add('unknown_payment');continue
        delta=-abs(a) if kind=='refund' else a-paid[s,j] if sem=='raise_to' else a
        paid[s,j]+=delta
        if kind=='allin':blocked.add('side_pot_unknown')
        if s==street:cur[j]=paid[s,j]
        prior+=delta
    due=max(cur.values(),default=0)-cur[i]
    legal=x.get('legal')
    if legal is not None:
        due=next((z['additional_cost'] for z in legal if z['action_type']=='CALL'),0)
    if x.get('stacks') and x.get('ring') and x.get('ante') is not None:
        stack={str(j):v-x['ante']-sum(a for (st,h),a in paid.items() if h==j) for j,v in zip(x['ring'],x['stacks'])}
    effective=None
    if stack and x.get('live') and len(x['live'])>1:
        effective=min(stack[str(i)],max(stack[str(j)] for j in x['live'] if j!=i))
        if effective<0 or due>stack[str(i)]:blocked.add('short_or_refund')
    if x.get('ante')!=3:blocked.add('ante')
    if x.get('actor') is None or not x.get('active') or not p:blocked.add('public_missing')
    if hero:
        try:
            if len(hero)!=2:raise ValueError()
            validate_cards(hero+(b or []))
        except (ValueError,TypeError):blocked.add('bad_cards');hero=None
    card=describe(hero,b) if hero and b and len(b)>=3 and not blocked else None
    abstraction=dict(position=x['position'],actor=x['actor'],active=x['active'],dealt=x['dealt'],street=street,board=b,
        board_shape=[len(set(c[0] for c in b)),max(Counter(c[1] for c in b).values())] if b else None,
        features=card,route=x['prefix'],pot_bb=p/bb if p else None,call_bb=due/bb if not blocked else None,
        call_pot=due/p if p and not blocked else None,effective_bb=effective/bb if effective is not None else None,
        spr=effective/p if effective is not None and p else None,squid=x.get('squid'))
    exact=[];similar=[];public=[];reasons=Counter()
    if not blocked:
        for name,k in index:
            if k['street']!=street:continue
            s=compare(x,k)
            if matches(x,k,s) and x.get('ante')==k['rules']['ante']:exact.append(name);continue
            failed=[f for f in ['blinds','dealt','active','actor','prefix'] if s[f]!='=']
            if not failed and s['pot']=='=':public.append(name)
            if any(f!='prefix' for f in failed):reasons.update(failed);continue
            if k['game']!='chip_only' or x['game'] not in ('standard','classic_squid') or x.get('ante')!=k['rules']['ante']:continue
            if street!='preflop' and s['board']!='=':continue
            if not hero or s['game']!='=' or s['board']!='=' or x['blockers']:continue
            if not x.get('forced_verified') or x.get('confirmed_rules')!=k['rules'] or x.get('order')!=k['order']:continue
            if any(x.get(f)!=k[f] for f in ['tree','range_model','utility']):continue
            validate_cards(hero+b)
            dist=distance(x,k)
            if dist and (s['prefix']!='=' or s['pot']!='=' or s['stacks']!='='):
                similar.append(dict(id=name,scope='research_analogue',distance=dist,ev_error=None,fields=s))
    math={}
    if not blocked and due>0:
        math['gross_call_price']=due/(p+due)
        math['basis']='full matched call before rake; no later money; not a required win rate in side pots'
    if not blocked and street=='river' and hero and x['active']==2 and legal and any(z['action_type']=='CHECK' for z in legal):
        validate_cards(hero+b);eq=equity(tuple(hero),tuple(b))
        math.update(equity=eq,ev=eq*(p-min(.03*p,18)),basis='uniform legal opponent cards; forced checkdown, 3% cap18 chips only')
    return dict(level='L1' if len(exact)==1 else 'L2' if similar else 'L3' if math else 'L4',exact=exact,similar=similar,math=math,public_only=public,abstract=abstraction,reasons=sorted(blocked),mismatch=dict(reasons),profile_samples=0,recommendation=None)
