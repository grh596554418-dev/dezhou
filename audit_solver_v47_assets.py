from pathlib import Path as P
import json,sqlite3,hashlib,zipfile,io,re,collections
sha=lambda b:hashlib.sha256(b).hexdigest()
out=P('poker_ai_pro_reports/solver_v47_inventory')
out.mkdir(exist_ok=True)
A={};errs=[];cnt=collections.Counter()
def scan(n,get):
 e=P(n).suffix.lower()
 if e not in '.zip .db .sqlite .sqlite3 .json .csv .cfr .mkr .gto .pio .yaml .toml .parquet .bin .jsonl'.split():return
 if e=='.jsonl' and not re.search('node|solver|strategy|range',P(n).name,re.I):return
 try:
  b=get()
  if e in ('.json','.csv','.toml','.yaml') and not (re.search('solver|strategy|range|node|p0f|cash_3_6|baseline_manifest',P(n).name,re.I) or re.search(rb'"(solver_version|package_hash|combo_ev|betting_tree|solver_name|result_sha256)"',b)):return
  h=sha(b);cnt[e]+=1
  if h in A:A[h]['copies']+=1;return
  a=A[h]=dict(path=n,copies=1,size=len(b),ext=e)
  if e=='.zip':
   with zipfile.ZipFile(io.BytesIO(b)) as z:
    for x in z.infolist():
     if not x.is_dir():scan(n+'!'+x.filename,lambda:z.read(x))
  elif b.startswith(b'SQLite format'):
   c=sqlite3.connect(':memory:');c.deserialize(b[:18]+bytes([1,1])+b[20:]);c.execute('pragma query_only=on')
   a['tables']=[x[0] for x in c.execute("select name from sqlite_master where type='table'")]
   for t in a['tables']:
    if re.search('solver|node|strategy|gto',t,re.I):a[t]=c.execute('select count(*) from "'+t.replace('"','""')+'"').fetchone()[0]
   if a.get('nodes'):
    k,p,ph,raw,config=c.execute('select key_json,package,package_hash,raw,config from nodes').fetchone()
    a.update(key=json.loads(k),package_ok=sha(p)==ph,raw_sha=sha(raw),config_sha=sha(config),fields=list(json.loads(p)))
    print(str(json.loads(p))[:220],str(config)[:160])
   c.close()
  elif e=='.json':
   j=json.loads(b)
   if isinstance(j,dict):a.update(status=j.get('status'),keys=list(j)[:12])
 except Exception as ex:errs.append([n,str(ex)])
for p in list(P().rglob('*'))+list(P('C:/Users/Administrator/Documents/xwechat_files').glob('*/msg/file/2026-12/*G5*.zip'))+list(P('C:/Users/Administrator/Downloads').glob('Poker_AI*1207.zip')):
 if p.is_file():scan(str(p),p.read_bytes)
print(cnt,collections.Counter(v['ext'] for v in A.values()),errs[:3])
print(set(P(v['path']).name for v in A.values() if v['ext']=='.json'))
(out/'assets.json').write_text(json.dumps(dict(counts=cnt,errors=errs,sha256=A),ensure_ascii=False),'utf8')
