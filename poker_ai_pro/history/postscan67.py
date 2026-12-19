"""Postflop response opportunities from complete streets of audited hand prefixes."""
from collections import Counter
from contextlib import closing, nullcontext
import json

from . import raise_responses as pre
from .action_profiles import cards, positions
from .approved66 import lookup
from .recovery66 import _ALIASES
from .response_models import training_allowed
from .store import connect, exact_player

STREETS=('flop','turn','river')


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _amount(e, raw, r, high, paid):
    k=e['kind']
    x=e['amount']
    _require(e['provenance']=='imported','unconfirmed_event')
    if raw:
        a=json.loads(e['raw_json'])
        _require(a==raw['actions'][e['seq']-1] and a['record_order']==e['seq']
                 and a['action']==k==a['original_action'] and a['street']==e['street']
                 and not a['is_inferred'] and a['player_id']==raw['players'][r['ordinal']-1]['player_id']
                 and _ALIASES.get(a['raw_name'],a['raw_name'])==r['observed_name']
                 and x is None and e['amount_semantics'] is None and e['raw_amount']==json.dumps(a['amount']),
                 'raw_conflict')
        x=a['amount']
        if k=='raise' and paid:
            raise ValueError('unknown_raise_semantics')
        if k=='call' and x==high:
            x-=paid
    elif k not in ('fold','check'):
        _require(e['amount_semantics']==('raise_to' if k=='raise' else 'incremental'),'unknown_semantics')
    if k in ('fold','check'):
        _require(x is None or type(x) is int and x==0,'passive_amount')
        return 0
    _require(type(x) is int and x>0,'invalid_amount')
    return x-paid if k=='raise' else x


def _street(events, members, pos, order, active, invested, bb, hero, raw):
    pending=[s for s in order if s in active]
    paid=Counter()
    high=callers=0
    minimum=bb
    facing=None
    rows=[]
    for idx,e in enumerate(events):
        p,k=e['roster_ordinal'],e['kind']
        if k=='refund':
            _require(len(active)==1 and idx==len(events)-1 and facing and p==facing['raiser']
                     and e['amount']==high-max(paid[s] for s in members if s!=p),'refund_conflict')
            continue
        _require(len(active)>1 and pending and pending.pop(0)==p,'wrong_order')
        _require(k in ('bet','call','raise','fold','check'),'unsupported_action')
        r=members[p]
        delta=_amount(e,raw,r,high,paid[p])
        due=high-paid[p]
        if due:
            _require(k in ('call','fold','raise') and (k!='call' or delta==due),'invalid_response')
            if r['player_id'] is not None and r['player_id']!=hero and r['observed_name']!='Zoom11':
                a=facing['raiser']
                own,other=r['stack_start'],members[a]['stack_start']
                eff=min(own-invested[p]-due,other-invested[a]) if own is not None and other is not None else None
                size,depth=pre.bands(facing['increase'],facing['pot_before'],eff,bb)
                rows.append(dict(street=e['street'],seq=e['seq'],player_id=r['player_id'],action=k,
                    active=len(active),position=pos[p],seat=r['seat'],size=size,depth=depth,
                    prior_call=callers>0,prior_call_count=callers,faced=due,raise_to=high,**facing))
        else:
            _require(k in ('check','bet') and high==0,'invalid_open')
        if k in ('raise','bet'):
            increase=delta-due
            _require(increase>=minimum,'short_increase')
            facing=dict(increase=increase,pot_before=sum(invested.values()),raiser=p,raise_seq=e['seq'],
                        raise_number='reraise' if high else 'first',raise_active=len(active))
            high+=increase
            minimum=increase
            callers=0
            i=order.index(p)
            pending=[s for s in order[i+1:]+order[:i] if s in active]
        if k=='fold':active.remove(p)
        if k=='call':callers+=1
        invested[p]+=delta
        paid[p]+=delta
        _require(r['stack_start'] is None or invested[p]<r['stack_start'],'stack_or_allin')
    _require(not pending or len(active)==1,'incomplete_street')
    return rows


def _extract(db,h,hero,flow):
    key=h['id']
    roster=list(db.execute('SELECT * FROM roster WHERE hand_id=? ORDER BY ordinal',(key,)))
    events=list(db.execute('SELECT * FROM events WHERE hand_id=? ORDER BY seq',(key,)))
    first=[e for e in events if e['street']=='preflop']
    _require(events[:len(first)]==first and len(first)>=2,'invalid_prefix')
    rs=[r for r in roster if r['dealt']!=0]
    raw=None
    if not pre._layout(rs):
        projected=lookup(h,roster,first)
        _require(projected is not None,'no_recovery')
        rs,first,_=projected
        raw=json.loads(h['raw_json'])
    physical,relative=pre._layout(rs)
    pos=positions(rs,h['button_seat']) if physical else relative
    members={r['ordinal']:r for r in rs}
    active=set(members)
    order=[e['roster_ordinal'] for e in first[:2]]
    _require(all(e['kind']=='blind' for e in first[:2]),'invalid_blinds')
    if physical:
        clockwise=[r['ordinal'] for r in sorted(rs,key=lambda x:-x['seat'])]
    else:
        clockwise=sorted(active,key=lambda s:pre._POSITION_ORDER.index(pos[s]))
    i=clockwise.index(order[0])
    order=clockwise[i:]+clockwise[:i]
    _require(order[1]==first[1]['roster_ordinal'],'incorrect_bb')
    if len(order)==2:order.reverse()  # heads-up BB acts first postflop
    invested=dict.fromkeys(active,h['sb'])
    for e in first:
        p=e['roster_ordinal']
        if e['kind']=='fold':active.remove(p)
        if e['kind']=='raise':invested[p]=h['sb']+e['amount']
        if e['kind'] in ('blind','call'):invested[p]+=e['amount']
        _require(e['kind']!='refund' and (members[p]['stack_start'] is None or
                 invested[p]<members[p]['stack_start']),'preflop_refund_or_allin')
    board=cards(h['board_raw'],(3,4,5))
    cursor=len(first)
    for n,street in enumerate(STREETS,3):
        if len(active)<2 or cursor>=len(events):return
        _require(board and len(board)>=n,'missing_board')
        start=cursor
        while cursor<len(events) and events[cursor]['street']==street:cursor+=1
        _require(cursor>start,'missing_street')
        street_events=events[start:cursor]
        _require(all(e['seq']==j for j,e in enumerate(street_events,start+1)),'sequence_gap')
        result=_street(street_events,members,pos,order,active,invested,h['bb'],hero,raw)
        flow[street+'_complete']+=1
        if result:
            members94 = tuple(r["player_id"] for r in rs if r["player_id"])
            indirect = any(e["kind"] != "refund" and e["provenance"] != "imported" for e in first)
            for response in result:
                yield dict(response, participants94=members94, inferred94=indirect)


def scan(path,game,cutoff,source,audit=None,*,connection=None):
    before={}
    flow=Counter()
    with (nullcontext(connection) if connection is not None else closing(connect(path,read_only=True))) as db:
        if connection is None:db.execute('BEGIN')
        for _ in pre.scan(path,game,cutoff,source,before,connection=db):pass
        blocked={i for ids in before['excluded_hands'].values() for i in ids}
        hero=exact_player(db,'wepoker','Zoom11')
        for h in db.execute(_HANDS,(cutoff,source,*game)):
            if h['id'] in blocked or not h['sha256']:continue
            metadata=dict(hand_id=h['id'],game=tuple(game),source_sha256=h['reviewed_video'] or h['sha256'],
                source_archive_sha256=h['sha256'],source_label=h['legacy_source'],
                as_of_julian=max(h['as_of'],h['correction'] or h['as_of']))
            if not training_allowed(metadata) or not training_allowed(dict(metadata,source_sha256=h['sha256'])):
                flow['held_out']+=1
                continue
            try:
                for row in _extract(db,h,hero,flow):
                    flow[row['street']+'_responses']+=1
                    yield dict(row,**metadata)
            except (ValueError,KeyError,IndexError,TypeError) as exc:
                flow['stop_'+str(exc) if type(exc)==ValueError else 'invalid_evidence']+=1
    if audit is not None:audit.update(flow=dict(flow),preflop=before['flow'])


_HANDS="""SELECT h.*,s.sha256,
            COALESCE(CASE WHEN json_extract(h.raw_json,'$.ended_utc') LIKE '%Z'
                        OR json_extract(h.raw_json,'$.ended_utc') LIKE '%+00:00'
                    THEN julianday(json_extract(h.raw_json,'$.ended_utc')) END,
               (SELECT min(julianday(a.created_utc)) FROM audits a WHERE a.hand_id=h.id
                AND a.code IN ('reviewed_legacy_source','reviewed_capture_hand','verified_replay_auto_import'))) AS as_of,
            julianday(?) AS cutoff,
            EXISTS(SELECT 1 FROM duplicate_reviews d JOIN hands linked
                   ON linked.id=CASE WHEN d.first_hand=h.id THEN d.second_hand ELSE d.first_hand END
                   JOIN sources linked_source ON linked_source.id=linked.source_id
                   WHERE h.id IN (d.first_hand,d.second_hand) AND d.status<>'distinct'
                   AND linked_source.sha256=?) AS linked_source,
            (SELECT json_extract(a.details_json,'$.video_sha256') FROM audits a WHERE a.hand_id=h.id
             AND a.code='reviewed_preflop_seats_corrected'
             AND json_extract(a.details_json,'$.video_sha256') IS NOT NULL
             ORDER BY a.id DESC LIMIT 1) AS reviewed_video,
            (SELECT max(julianday(a.created_utc)) FROM audits a WHERE a.hand_id=h.id
             AND a.code='reviewed_preflop_seats_corrected') AS correction
            FROM profile_hands h JOIN sources s ON s.id=h.source_id
            WHERE (h.sb,h.bb,h.mode)=(?,?,?) ORDER BY h.id"""
