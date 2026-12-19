from pathlib import Path
from collections import Counter
import json
root=Path('poker_ai_pro_reports')
p1=json.loads((root/'phase1_v41_two_recordings/windows.json').read_bytes())
output=root/'phase2_v42_two_recordings'
output.mkdir(exist_ok=True)
result={}
for code,session in (('A','20261208_012240_577d5758'),('B','20261211_002515_c52b363a')):
    prior=root/f'{session}_full_v41'
    now=root/f'{session}_full_v42_publish'
    old,new=[json.loads((p/'summary.json').read_bytes()) for p in (prior,now)]
    def logs(p):
        with (p/'panel.p2g54.jsonl').open(encoding='utf8') as f:
            events={}
            for line in f:
                row=json.loads(line)
                snap=row.get('input_snapshot') or {}
                replay=snap.get('replay') or {}
                frame=replay.get('frame')
                if frame is not None:events[frame]=row
            return events
    def opening_events(p):
        with (p/'frames.jsonl').open(encoding='utf8') as f:
            return [(r['frame'],r.get('dealer'),r['start_kind']) for r in map(json.loads,f) if r.get('start_kind')]
    before_starts,after_starts=map(opening_events,(prior,now))
    assert before_starts==after_starts,(code,before_starts,after_starts)
    current=logs(now)
    entries=[]
    for row in (r for r in p1 if r['session']==code):
        w=row['window']
        matches=[x for x in new['details'] if x['street']==w['street'] and w['start']<=x['end'] and x['start']<=w['end']]
        ev=next((x['ev'] for x in matches if x['ev'] is not None),None)
        f=ev if ev is not None else next((x['reason_frame'] for x in matches if x['reason_frame'] is not None),None)
        record=current.get(f,{})
        snap=record.get('input_snapshot') or {}
        replay=snap.get('replay') or {}
        state=snap.get('state') or {}
        entries.append(dict(id=row['id'],old_window=w,new_windows=matches,ev_frame=ev,
             stage2_target=row['phase']=='2',prior_reason=row['first_blocker'],
             new_reason=record.get('failure_reason'),before_state=row.get('current_state'),
             after_state=state,stack_evidence=replay.get('folded_stack_evidence'),
             new_dealt_order=(replay.get('legal_rule_profile') or {}).get('clockwise_dealt_seats'),
             prior_visual_sheet=row.get('original_contact_sheet'),prior_visual_sheet_row=row.get('sheet_row')))
    saved=sum(x['old_window']['ev'] is not None and x['ev_frame'] is not None for x in entries)
    assert saved==old['ev_windows'],(code,saved)
    result[code]=dict(summary={k:v for k,v in new.items() if k not in ('details','blocked')},old_ev=old['ev_windows'],
                      preserved=saved,new_ev=[x['ev_frame'] for x in entries if x['old_window']['ev'] is None and x['ev_frame'] is not None],
                      stage2_remaining=[x['id'] for x in entries if x['stage2_target'] and x['ev_frame'] is None],
                      remaining_first_causes=new['blocked'],opening_events=after_starts,windows=entries)
(output/'window_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
for k,v in result.items():print(k, v['summary'],v['new_ev'],v['stage2_remaining'])
