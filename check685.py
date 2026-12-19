from replay60 import *
if __name__=='__main__':
    v,m,logs=paths(Path(sys.argv[1]),'a')
    t=StateTracker(require_table_id=False)
    rows=[]
    for i,o in enumerate(read((str(v),574,[x['capture_ns'] for x in m[574:687]])),574):
        s=t.apply(o)
        row=dict(frame=i,status=s.status,hand=s.hand_id,expected_hand=m[i]['hand'],dealer=s.dealer,
                 count=o.fields.get('squid.remaining',Field()).value,adopted=s.squid_remaining)
        rows.append(row)
    print(rows[-5:])
    Path('poker_ai_pro_reports/window685.json').write_text(json.dumps(rows,indent=2))


