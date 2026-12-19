"""Fresh seed-521 fixed 4800 comparisons of the two primary actions on each changed group."""
from audit98 import check
from replay82 import Path, json, groups, history_sha, ProcessPoolExecutor
import sys
def more(root):
    delta=json.loads(Path('poker_ai_pro_reports/delta100.json').read_bytes())
    jobs={j[0]['input']:j for j in groups(root)[0]}
    assert __debug__
    work=[(jobs[r['input']],r) for r in delta['runs'] if r['transition'] in ('action','size')]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(check,work))
    assert history_sha(root/'poker_ai_pro_history.sqlite')==delta['history_sha']
    return dict(seed=521,n=4800,rows=rows)
if __name__=='__main__':
    d=more(Path(sys.argv[1]))
    print([(r['key'],r['repeat']) for r in d['rows']])
    Path(sys.argv[2]).write_text(json.dumps(d,indent=1),encoding='utf8')
