"""Verify shipped strategy sources and reproduce local finite-game solutions."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
from math import isclose
from pathlib import Path
import json,sqlite3,sys
from poker_ai_pro import lookup59,catalog58
from poker_ai_pro.cert59 import verify
from poker_ai_pro.solve73 import solve
from verify_catalog58 import game,direct,response

ROOT=Path(__file__).resolve().parent/'poker_ai_pro_reports'


def audit(folder):
    if not __debug__:raise RuntimeError('Use Python without -O')
    provenance=json.loads((ROOT/'oracle58.json').read_bytes())
    sources={}
    for file,key in [('catalog9.py','catalog9_sha256'),('results/catalog.sqlite','source_sha256'),
                     ('results/migration.json','migration_sha256')]:
        sources[file]=sha256((folder/file).read_bytes()).hexdigest()
        assert sources[file]==provenance[key]
    catalog=catalog58._read()
    records={}
    uri=(folder/'results/catalog.sqlite').resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True)) as db:
        assert db.execute('pragma integrity_check').fetchall()==[('ok',)]
        for k,ctx,policy,v in db.execute("select id,context,policy,version from nodes where stage='river' order by id"):
            assert sha256(ctx.encode()).hexdigest()==k and v==provenance['source_version']
            c,p=json.loads(ctx),json.loads(policy)
            key=catalog58._key(c)
            n=catalog['nodes'][key]
            assert c==n['context'] and p['iterations']==500
            g=game(c)
            x,y=direct(g)
            assert g[0]==p['oop'] and g[1]==p['ip']
            for cards,raw,bet in zip(g[0],p['bet'],x,strict=True):
                assert abs(n['bet'][cards]-raw)<1e-9 and abs(raw-bet)<1e-9
            assert all(abs(a-b)<1e-9 for a,b in zip(p['call'],y,strict=True))
            _,gap,hand=response(g,x,y)
            assert all(abs(a-b)<1e-9 for a,b in zip(n['gap'],gap,strict=True))
            records[key]=dict(max_gap=float(max(gap)),hand_loss=float(hand))
    assert records.keys()==catalog['nodes'].keys() and len(records)==126
    direct_hits=Counter()
    for ctx,level in catalog58.cases():
        result=catalog58.lookup(ctx)
        assert result['level']==level
        direct_hits[level]+=1
    river=dict(source_sha256=sources,catalog_sha256=catalog58.EXPECTED,
               cases=direct_hits,recomputed=len(records),
               max_gap=max(x['max_gap'] for x in records.values()),
               max_hand_loss=max(x['hand_loss'] for x in records.values()),
               scope='Canonical heads-up OOP river, 500 regret iterations, discrete bet/check, no raise. L2 lookup only; not a new solve.')
    rows=lookup59._read(lookup59.ASSET.read_bytes(),lookup59.EXPECTED)
    solutions={}
    for key,r in rows.items():
        a=r['matrix']
        verify(a,r['cert'])
        new=solve(a)
        assert new['lower']<=r['cert']['upper']+1e-6 and new['upper']>=r['cert']['lower']-1e-6
        solutions[key]=dict(street=r['street'],active=r['active'],eligible=r['eligible'],actions=r['moves'],
                            matrix_sha256=sha256(json.dumps(a,separators=(',',':')).encode()).hexdigest(),**new)
    summary=dict(catalog_sha256=lookup59.EXPECTED,solved=len(solutions),
                 by_street=Counter(x['street'] for x in solutions.values()),
                 eligible=sum(x['eligible'] for x in solutions.values()),
                 max_gap=max(x['gap'] for x in solutions.values()),
                 scope='Re-solved stored sampled matrices only. Eligibility and runtime matching are separate from numerical LP certification.')
    print(river['cases'],river['max_gap'],summary)
    return dict(river=river,squid=summary,solutions=solutions)


if __name__=='__main__':
    out=audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path('D:/项目/德州/lab9'))
    (ROOT/'solver73.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':')),encoding='utf8')
