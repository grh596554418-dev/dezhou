from collections import Counter
import json
import sys
from pathlib import Path
from statistics import median
from math import ceil
root=Path('poker_ai_pro_reports')
def lines(path):
    with path.open(encoding='utf8') as f:return list(map(json.loads,f))
def read(p):return json.loads(p.read_bytes())
run = sys.argv[1] if len(sys.argv) > 1 else 'v44_display'
b_run = sys.argv[2] if len(sys.argv) > 2 else run
output = ('v44_display_window_audit.json' if run == 'v44_display' else
          f'{run}_window_audit.json' if b_run == run else f'{run}_{b_run}_window_audit.json')
prior_display = read(root/'v44_display_window_audit.json') if run != 'v44_display' else None
out={}
for code,session,n in [('A','20261208_012240_577d5758',2160),('B','20261211_002515_c52b363a',4984)]:
    previous=root/f'{session}_full_v43_release'
    current_run = run if code == 'A' else b_run
    path=root/f'{session}_full_{current_run}'
    frames=lines(path/'frames.jsonl')
    assert len(frames)==n and [x['frame'] for x in frames]==list(range(n))
    transitions=lines(path/'display_transitions.jsonl')
    shown=lines(path/'training_advice.jsonl')
    baseline=read(previous/'summary.json')
    expected=[w for w in baseline['details'] if w['ev'] is not None]
    oldlog=Path('live_recordings')/session/'training_advice.jsonl'
    history=lines(oldlog) if oldlog.exists() else []
    limits=[]
    for item in baseline['details']:
        start,end=item['start'],item['end']
        rows=frames[start:end+1]
        displayed=[x for x in shown if start<=x['frame']<=end]
        retained=[r for r in rows if r.get('ledger_status')=='READY']
        event_rows=[r for r in transitions if start<=r['frame']<=min(end+1,n-1)]
        for d in displayed:
            f=frames[d['frame']]
            assert f['hero'] and f['hand']==d['hand'],(code,d['frame'])
            assert d['decision_frame']<=d['frame'] and len(d['actions'])<=3
            d['milliseconds_from_input']=round((d['rendered_monotonic']-
                                                  frames[d['decision_frame']]['arrival_monotonic'])*1000,2)
            d['next_clear']=next((x for x in transitions
                                  if x['monotonic']>=d['rendered_monotonic']
                                  and 'EV' not in x['text']),None)
        widget_only=[r for r in event_rows if r['frame']<=end
                     and frames[r['frame']]['hero'] and r['text'].startswith(
                     '模拟下注建议 | 条件近似 EV')] if not displayed else []
        missing=None
        if not displayed and not widget_only:
            if not retained or any('等待完整账本' in r['text'] for r in event_rows
                                   if r['frame']<=end):missing='input_or_ledger_blocked'
            elif any('过期' in r['text'] for r in event_rows):missing='expired'
            elif any('计算中' in r['text'] for r in event_rows):missing='compute_or_state_change_before_render'
            else:missing='ready_not_rendered'
        old=[r for r in history if start<=r['frame']<=end]
        def actions(record):return {(a['action'], a['target']) for a in record['actions']}
        old_info=[dict(record=x,overlapping_actions=[list(a) for a in sorted(
                       actions(x)&set().union(*(actions(y) for y in displayed)))],
                       same_actions=any(actions(x)==actions(y) for y in displayed)) for x in old]
        limits.append(dict(window=item,ledger_ready_frames=[r['frame'] for r in retained],
                 frames=rows,rendered=displayed,widget_only_display=widget_only,
                 transitions=event_rows,failure_category=missing,
                 historical_display=old_info))
    delays=[w['rendered'][0]['milliseconds_from_input'] for w in limits if w['rendered']]
    record=dict(frames=n,windows=len(limits),previous_ev_count=len(expected),
         preserved_ready=sum(w['window']['ev'] is not None and bool(w['ledger_ready_frames']) for w in limits),
         displayed_windows=len(delays)+sum(bool(w["widget_only_display"]) for w in limits),
         widget_only_windows=[w["window"]["start"] for w in limits if w["widget_only_display"]],
         rendered_events=len(shown),
         preserved_displayed=sum(w['window']['ev'] is not None and bool(w['rendered']) for w in limits),
         old_actual_log_events=len(history) if oldlog.exists() else None,
         formal_suggestions=sum(x.get('decision_status')=='DECISION_READY' for x in frames),
         first_display_ms_median=median(delays) if delays else None,
         first_display_ms_p95=sorted(delays)[ceil(.95*len(delays))-1] if delays else None,
         failure_groups=dict(Counter(w['failure_category'] for w in limits if w['failure_category'])),
         starts=[(r['frame'],r['dealer'],r['start_kind']) for r in frames if r.get('start_kind')],
         per_window=limits)
    before_starts=[(r['frame'],r['dealer'],r['start_kind']) for r in lines(previous/'frames.jsonl') if r.get('start_kind')]
    assert len(record['starts'])==len(before_starts)
    assert all((d,k)==(old_d,old_k) and -1<=f-old_f<=0
               for (f,d,k),(old_f,old_d,old_k) in zip(record['starts'],before_starts))
    assert record['preserved_ready']==len(expected)
    record['verified_openings']=sum(kind=='opening' for _,_,kind in before_starts)
    record['same_frame_events']=sum(d['frame']==d['decision_frame'] for d in shown)
    record['source_sha256']=frames[0]['source_sha256']
    if prior_display is not None:
        last = {w["window"]["start"]: w for w in prior_display[code]["per_window"]}
        record["missing_v44_displays"] = []
        record["new_displays"] = []
        for w in limits:
            index = w["window"]["start"]
            previous_window = last[index]
            visible = w["rendered"] or w["widget_only_display"]
            if previous_window["rendered"] and not visible:
                record["missing_v44_displays"].append(index)
            elif visible and not previous_window["rendered"]:
                record["new_displays"].append(index)

    out[code]=record
    print(code,{k:v for k,v in record.items() if k not in ('per_window','starts')})
(root/output).write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
