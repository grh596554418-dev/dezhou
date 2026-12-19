"""Research utilities. No dependencies on the panel or player database."""
from pathlib import Path
import hashlib,json,sys
here=Path(__file__).resolve().parent
project=here.parent if (here.parent/'poker_ai_pro').exists() else Path(r'D:\项目\德州')
sys.path.insert(0,str(project))
out=here/'results'
def dump(d):return json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,d):
    out.mkdir(exist_ok=True)
    tmp=out/(name+'.tmp')
    tmp.write_text(dump(d),'utf8')
    tmp.replace(out/name)
