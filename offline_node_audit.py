"""Offline-only exact import audit. No deployment or recommendation."""
import json, hashlib, math
from pathlib import Path

from collections import Counter
from poker_ai_pro.g54.strategy.offline_compare import configuration, normal, compare, load_artifact

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',',':')).encode()).hexdigest()

def key_for(record):
    k=normal(configuration(record))
    k['board'][:3]=sorted(k['board'][:3])
    return k

def lookup(record, manifests, tree, approved=(), synthetic=False, scope='CHIP_ONLY'):
    key=key_for(record)
    rejected=Counter()
    hits={}
    for path in manifests:
        try:
            data=path.read_bytes()
            m=json.loads(data)
            h=hashlib.sha256(data).hexdigest()
            if not synthetic and h not in approved:
                rejected['UNREVIEWED']+=1
                continue
            if m.get('data_class')!=('SYNTHETIC' if synthetic else 'VERIFIED'):
                rejected['NAMESPACE']+=1
                continue
            if m.get('value_scope')!=scope:
                rejected['SCOPE']+=1
                continue
            gap,target=m.get('actual_gap_bb'),m.get('target_gap_bb')
            if m.get('convergence_status')!='CONVERGED' or not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (gap,target)) or gap>target:
                rejected['UNCONVERGED']+=1
                continue
            cfg=load_artifact(path.parent,m['configuration'])
            node=cfg['decision']
            node['board'][:3]=sorted(node['board'][:3])
            if digest(node)!=digest(key):
                rejected['KEY_MISMATCH']+=1
                continue
            result=compare(record,path,tree,synthetic=synthetic,approved_manifest_sha256=h if not synthetic else None)
            if result['status'] not in ('SYNTHETIC_MATCH','VERIFIED_OFFLINE_MATCH'):
                rejected[result['status']]+=1
                continue
            if any(set(row['frequencies'])!={k for k,v in (row['ev'] or {}).items() if v is not None} for row in result['combos']):
                rejected['RANGE_ONLY']+=1
                continue
            hits[digest(sorted(result['combos'],key=lambda r:r['cards']))]=result
        except (ValueError,KeyError,TypeError,IndexError,OSError,AttributeError):
            rejected['INVALID']+=1
    return dict(key=digest(key),rejected=dict(rejected),status='CONFLICT' if len(hits)>1 else 'NO_MATCH' if not hits else next(iter(hits.values()))['status'],
                comparison=next(iter(hits.values())) if len(hits)==1 else None,recommendation=None)

def audit():
    r=Path('poker_ai_pro_reports')
    inventory=r/'solver_v47_inventory'
    assets=json.loads((inventory/'assets.json').read_bytes())['sha256']
    research=[dict(hash=h,nodes=a['nodes'],reason=a['key']['data_class']) for h,a in assets.items() if a.get('nodes')]
    prior=json.loads((r/'v47_final_a_v47_final_b_window_audit.json').read_bytes())
    assert all(a["reason"]=="RESEARCH" for a in research)
    output=dict(real_nodes=research,approved_manifests=[],requests=[json.loads(p.read_bytes())['missing'] for p in sorted(r.glob('solver_request*.json'))])
    for code in 'AB':
        folder=next(r.glob('*full_v47_final_'+code.lower()))
        records={}
        statuses={}
        errors=Counter()
        for line in (folder/'panel.p2g54.jsonl').read_bytes().splitlines():
            j=json.loads(line)
            if j.get('ledger_status')!='READY':continue
            try:
                k=key_for(j)
                statuses[j['input_snapshot']['replay']['frame']]=lookup(j,[],None,scope='CLASSIC_SQUID_FULL')['status']
                records[j['input_snapshot']['replay']['frame']]=dict(key=digest(k),game=k['game'],street=k['street'],active=len(k['active']),unknown=[n for n,v in k['rules'].items() if v is None])
            except Exception as e:errors[str(e)[:90]]+=1
        windows=[]
        for item in prior[code]['per_window']:
            w=item['window']
            found=next((i for i in range(w['start'],w['end']+1) if i in records),None)
            windows.append(dict(start=w['start'],ready=bool(item['ledger_ready_frames']),frame=found,status=statuses.get(found,'INPUT_UNAVAILABLE'),decision=records.get(found)))
        output[code]=dict(windows=windows,errors=dict(errors),keys=sum(bool(w['decision']) for w in windows),ready=sum(w['ready'] for w in windows))
        print(code,len(windows),output[code]['ready'],output[code]['keys'],errors.most_common(2))
    output['matches']=sum(w.get('status')=='VERIFIED_OFFLINE_MATCH' for code in 'AB' for w in output[code]['windows'])
    (inventory/'offline_coverage.json').write_text(json.dumps(output,indent=2),'utf8')

if __name__=='__main__':audit()

