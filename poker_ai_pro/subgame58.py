"""Exact lookup for explicitly declared v54 abstract games only."""
from hashlib import sha256
import json
from pathlib import Path
from functools import lru_cache
from copy import deepcopy
from types import MappingProxyType

RULES=MappingProxyType(dict(tree='HU check back or bet, call or fold, check down',
                            rake=False,squid=False,range_prior='uniform compatible pairs'))
SOURCE=Path(__file__).resolve().parents[1]/'poker_ai_pro_reports/ref54_dev.json'
SHA='a946ae663da407fa85c21d39263b4e7e3151eba628fb2c9db8322dee7055110b'
FIELDS='street board position route hero villain pot_bb bets_bb effective_bb'.split()


def _key(problem):
    if set(problem)-{'id','split'} != set(FIELDS)|set(RULES):
        raise ValueError('Expected explicit subgame and full scope')
    return json.dumps({k:problem[k] for k in FIELDS+list(RULES)},sort_keys=True,allow_nan=False)


@lru_cache(maxsize=1)
def _index(raw):
    if sha256(raw).hexdigest()!=SHA:
        raise ValueError('Invalid frozen reference digest')
    index={}
    for r in json.loads(raw)['records']:
        proof=r['proof']
        lo,hi=r['lower_bb'],r['upper_bb']
        if (r['split']!='dev' or not lo-1e-9<=proof['lp_bb']<=hi+1e-9
                or not 0<=hi-lo<=.01 or abs(proof['gap_bb']-(hi-lo))>1e-9
                or r['scope']!=RULES['tree']+', no rake or squid'):
            raise ValueError('Invalid LP certificate')
        k=_key(dict({f:r[f] for f in FIELDS},**RULES))
        index[k]=r
    if len(index)!=108:
        raise ValueError('Invalid development coverage')
    return index


def lookup(problem):
    try:
        k=_key(problem)
        r=_index(SOURCE.read_bytes()).get(k)
        if r is None:
            return dict(level='miss',reason='outside frozen v54 development games')
        return dict(level='L1',reason='exact restricted HU game only',source_sha256=SHA,
                    node_id=sha256(k.encode()).hexdigest(),reference=deepcopy(r))
    except (TypeError, ValueError, OSError) as exc:
        return dict(level='miss',reason=str(exc))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('problem',type=Path)
    print(json.dumps(lookup(json.loads(parser.parse_args().problem.read_bytes())),allow_nan=False))
