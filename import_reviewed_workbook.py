from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from hashlib import sha256
from collections import defaultdict
from contextlib import closing
import argparse,json,sqlite3,re
from poker_ai_pro.history import store
from poker_ai_pro.history.replay_import import import_verified

def tabs(path):
    with ZipFile(path) as z:
        for n in (1,2,3):
            rows=[]
            for r in ET.fromstring(z.read(f"xl/worksheets/sheet{n}.xml")).findall(".//{*}row"):
                rows.append({re.match("[A-Z]+",c.get("r"))[0]:("".join(c.itertext()) or None) for c in r})
            yield [{v:r.get(k) for k,v in rows[0].items()} | {"xlsx_row":i}
                   for i,r in enumerate(rows[1:],2)]

def copy(src,dst):
    with closing(store.connect(src,read_only=True)) as a, closing(sqlite3.connect(dst)) as b:
        a.backup(b)

def run(source, target, out, commit):
    digest=sha256(source.read_bytes()).hexdigest()
    hands,roster,events=tabs(source)
    assert (len(hands),len(roster),len(events))==(29,256,589)
    archive=out/"reviewed_staging.sqlite"
    before=out/"history_before.sqlite"
    clone=out/"history_trial.sqlite"
    copy(target,before)
    copy(before,clone)
    rejected={}
    staged=[]
    with store.transaction(archive) as db:
        for group in sorted({h["source"] for h in hands}):
            db.execute("insert into sources(locator,sha256,adapter,platform,imported_utc) values(?,?,?,?,?)",
                       (f"{source.resolve()}#{group}",digest,"reviewed_workbook","wepoker",store.utc_now()))
        for h in hands:
            key=h["hand_id"]
            rr=[r for r in roster if r["hand_id"]==key]
            aa=sorted((a for a in events if a["hand_id"]==key),key=lambda a:int(a["action_id"]))
            assert len({a["action_id"] for a in aa})==len(aa)
            names={r["player_name"]:i for i,r in enumerate(rr,1)}
            totals=defaultdict(int)
            blind=0
            for a in aa:
                name=a["player_name"]; kind=a["action"]; val=int(a["amount"] or 0); j=(a["street"],name)
                if name not in names:
                    rejected[key]="actor missing from roster"
                if kind=="raise": totals[j]=val
                elif kind in ("blind","call","bet","allin"): totals[j]+=val
                if kind=="blind": blind+=val
            gross=sum(totals.values())+3*len(rr)
            if blind!=9 or gross!=int(h["pot"]) or len(names)!=len(rr):
                rejected[key]=dict(gross=gross,posted=blind,workbook=h["pot"])
            if key in rejected: continue
            source_id=db.execute("select id from sources where locator=?",(f"{source.resolve()}#{h['source']}",)).fetchone()[0]
            raw=dict(hand=h,roster=rr,actions=aa,workbook_sha256=digest,
                     training_status="holdout_source_or_unverified_physical_seats")
            settlement=dict(displayed_pot=int(h["pot"]), observed_net={r["player_name"]:int(r["net"]) for r in rr if r["net"] is not None},
                            notes=h["notes"])
            if key=="vid_1204_c06_h1":settlement.update(payouts=[1491,1491],rake=0)
            id=db.execute("""insert into hands(source_id,external_key,content_hash,legacy_source,table_key,timestamp_raw,
                 timestamp_basis,sb,bb,mode,board_raw,raw_json,dedup_key,settlement_json,review_status)
                 values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,'verified')""",
                 (source_id,key,store.digest(raw),h["source"],h["room"],h["start_time"],"workbook_local_time_unknown_zone",
                  3,6,"classic_squid",",".join((h["board"] or "").replace(","," ").split()),store.json_text(raw),
                  store.digest([h["source"],key]),store.json_text(settlement))).lastrowid
            for r in rr:
                name=r["player_name"]; ordinal=names[name]
                cards=(r["hole_cards"] or "").replace(","," ").split()
                db.execute("insert into roster(hand_id,ordinal,observed_name,position,dealt,hole_cards_raw) values(?,?,?,?,1,?)",
                           (id,ordinal,name,r["position"],",".join(cards) or None))
                if len(cards)==2:
                    # Folded players who showed are voluntary reveals. Surviving players at a
                    # terminal showdown use showdown, unless the workbook explicitly says otherwise.
                    folded=any(a["player_name"]==name and a["action"]=="fold" for a in aa)
                    kind="voluntary" if folded or sum(a["action"]=="fold" for a in aa)>=len(rr)-1 else "showdown"
                    db.execute("insert into opponent_reveals(hand_id,roster_ordinal,kind,cards,evidence) values(?,?,?,?,?)",
                              (id,ordinal,kind,",".join(cards),f"user-reviewed workbook {digest} hand_players row {r['xlsx_row']}"))
            for seq,a in enumerate(aa,1):
                db.execute("""insert into events(hand_id,seq,roster_ordinal,street,kind,amount,raw_amount,amount_semantics,raw_json,provenance)
                              values(?,?,?,?,?,?,?,?,?,?)""",
                           (id,seq,names[a["player_name"]],a["street"],a["action"],int(a["amount"] or 0),
                            a["amount"],"raise_to" if a["action"]=="raise" else "incremental",
                            store.json_text(a),"inferred" if a["is_inferred"]=="1" else "imported"))
            staged.append(id)
    def inspect(path):
        with closing(store.connect(path,read_only=True)) as db:
            return dict(hands=db.execute("select count(*) from hands").fetchone()[0],
                        integrity=db.execute("pragma integrity_check").fetchone()[0],
                        foreign_keys=len(list(db.execute("pragma foreign_key_check"))),
                        rows=[tuple(r) for r in db.execute("""select h.id,h.external_key,h.source_id,
                             (select count(*) from events where hand_id=h.id),(select count(*) from roster where hand_id=h.id),
                             (select count(*) from opponent_reveals where hand_id=h.id)
                             from hands h join sources s on s.id=h.source_id where s.sha256=? order by h.id""",(digest,))])
    trial=import_verified(archive,clone,staged)
    repeat=import_verified(archive,clone,staged)
    result=dict(workbook=str(source),sha256=digest,before=inspect(before),trial=trial,trial_repeat=repeat,trial_db=inspect(clone),pending=rejected)
    assert repeat["inserted"]==0 and result["trial_db"]["integrity"]=="ok" and not result["trial_db"]["foreign_keys"]
    if commit:
        result["formal"]=import_verified(archive,target,staged)
        result["formal_repeat"]=import_verified(archive,target,staged)
        result["formal_db"]=inspect(target)
        assert result["formal_repeat"]["inserted"]==0
        assert result["formal_db"]["integrity"]=="ok" and not result["formal_db"]["foreign_keys"]
        assert result["formal_db"]["hands"]==result["before"]["hands"]+result["formal"]["inserted"]
    (out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k not in {"before","trial_db","formal_db"}},ensure_ascii=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("workbook",type=Path);p.add_argument("--db",type=Path,default=Path("poker_ai_pro_history.sqlite"))
    p.add_argument("--out",type=Path,required=True);p.add_argument("--commit",action="store_true")
    a=p.parse_args();a.out.mkdir(exist_ok=True)
    run(a.workbook,a.db,a.out,a.commit)
