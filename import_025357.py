import collections
import sqlite3

NAMES=dict(A='小黑牙膏',B='顺风顺水顺',D='混炸69',E='GG水上',F='诈唬女王',
           G='奶茶你泡不',I='我的哪哪很',J='熬鹰688',K='不要B我嘛')
# First frame, button, board, contested pot, result, and chronological actions.
HANDS=[
 ('025357','A','8d,6s,Ah,9d,7h',747,'J',
  'Ib3 Jb6 Gf Ff Ef Kf Br27 Af Ic24 Jc21','Ix Jx Bt72 If Jc72','Jx Bx','Jt249 Bc249'),
 ('025442','I','7h,8c,2h',309,'A',
  'Jb3 Gb6 Ff Ec6 Kf Br30 Ac30 Ic30 Jf Gf Ec24','Ex Bt78 Ar234 If Ef Bf','',''),
 ('025521','J','6h,3d,Tc,Qc,4h',2493,'F',
  'Gb3 Fb6 Ec6 Dr63 Kf Bf Af Ic63 Jf Gf Fr288 Ef Da1197 If Fc909','','',''),
 ('025618','G','2c,Kc,7d,9h',276,'I',
  'Fb3 Eb6 Dc6 Kf Bc6 Af Ic6 Jc6 Gc6 Fc3 Ex','Fx Ex Dx Bx It69 Jf Gc69 Ff Ef Dc69 Bf','Dx It276 Gf Df',''),
 ('025733','F','7c,2d,6c,Ad,8c',2420,'D',
  'Eb3 Db6 Kc6 Br30 Af Ir66 Jc66 Gf Ff Ef Dc60 Ka1330 Bf If Jf Dc1048','','',''),
 ('025845','E','Ks,8s,8h,2d,Ts',4199,'G',
  'Db3 Kb6 Bf Ac6 If Jc6 Gc6 Ff Ef Dc3 Kr75 Ac69 Jc69 Gc69 Df','Kx Ax Jt333 Gr834 Kf Af Jr2334 Gc1099','',''),
 ('030009','D','7s,Ad,Js,2s,4h',441,'K',
  'Kb3 Bb6 Ac6 Ic6 Jc6 Gf Ff Ef Dc6 Kc3 Bx','Kt42 Bf Af Ic42 Jc42 Df','Kt126 If Jc126','Kx Jx'),
 ('030100','K','3d,Qd,9h',855,'B',
  'Bb3 Ab6 Ic6 Jc6 Gf Fr60 Ec60 Df Kc60 Br345 Af If Jf Ff Ef Kc285','Bt291 Kf','',''),
 ('030224','B','7c,8c,5h,7h,2s',756,'I',
  'Ab3 Ib6 Jr48 Gf Fc48 Ef Df Kc48 Bf Af Ic42','Ix Jx Fx Kt267 Ic267 Jf Ff','Ix Kx','It756 Kf'),
 ('030324','A','Qd,4h,7h,Kh,9d',186,'F',
  'Ib3 Jb6 Gf Fc6 Ef Dc6 Kc6 Bf Af If Jx','Jx Ft66 Df Kf Jc66','Jx Fx','Jx Fx'),
 ('030424','I','3d,8c,6c,Ts,5h',2800,'B',
  'Jb3 Gb6 Ff Ec6 Df Kc6 Bc6 Af Ic6 Jf Gx','Gx Ex Kx Bx Ix','Gt42 Ef Kr216 Br750 If Gf Ka1398 Bc599',''),
 ('030545','J','9s,Jc,5h,8c,9h',420,'A',
  'Gb3 Fb6 Ec6 Dc6 Kc6 Bc6 Ac6 If Jc6 Gf Fx','Fx Ex Dx Kx Bx At87 Jf Ff Ef Dc87 Kc87 Bc87','Dx Kx Bx Ax','Dx Kx Bx Ax'),
 ('030654','G','2s,2d,Tc,Js,4d',462,'J',
  'Fb3 Eb6 Dc6 Kf Bc6 Ac6 If Jc6 Gc6 Ff Ex','Ex Dx Bx Ax Jt66 Gr198 Ef Df Bf Af Jc132','Jx Gx','Jt462 Gf'),
 ('030800','F','4h,4d,7h,2d,Ts',1272,'DE',
  'Eb3 Db6 Kf Bf Af Ic6 Jc6 Gc6 Ff Ec3 Dr45 Ic39 Jc39 Gc39 Ec39','Ex Dt252 If Jf Gf Ec252','Ex Dx','Et258 Dc258'),
 ('030900','E','5c,2d,Jh,Ad,7c',684,'E',
  'Db3 Kb6 Bf Af Ic6 Jf Gf Ff Er84 Df Kf Ic78','Ix Et102 Ic102','Ix Et138 Ic138','Ix Ex'),
]
CARDS={
 1:{'J':'Th,Jd','B':'As'},3:{'D':'Kd,Ah','F':'Qs,Ad'},
 5:{'D':'8s,8d','K':'Kd,As','I':'2h,7s','J':'Td,9c'},
 6:{'G':'Qh,8c','J':'8d,Jd'},7:{'K':'7d,Ah'},
 9:{'I':'Qs,7d'},10:{'F':'8c,Qh','J':'6s,3h'},
 11:{'K':'Qh,Tc','B':'8d,Td'},
 12:{'D':'Ts,Kd','K':'Kh,As','B':'Kc,Qd','A':'Ks,5c'},
 14:{'D':'8h,7s','E':'9s,7c'},15:{'E':'Qh,Qd','I':'Ks,5s'}
}
SHOWDOWNS={1:'JB',3:'DF',5:'DK',6:'GJ',7:'KJ',10:'FJ',11:'KB',12:'DKBA',14:'DE',15:'EI'}
NET={1:378,2:189,4:190,6:2170,7:251,11:1200}
PROOF=[
 '首帧已加注到27。翻牌105，两家各72至249，转牌无新增筹码，河牌两家各249至747。赢家亮JT，对家仅展示A♠。',
 '翻牌153；下注78、加到234、全桌弃牌，未跟的156退回，争夺309。',
 '翻前加到63、再加到288、全下1197。两家各1197，其余投入99，底池2493。保险显示另有支付，净值未确认。',
 '翻牌69，三家各69成276；转牌276无人跟。',
 '两家翻前分别投入1114和1330，差额216退回。争夺2420。混炸69三条8获牌局底池；保险与鱿鱼结算另显示。',
 '翻牌333，下注333、加到834、再加到2334、短码再付1099到1933，超额401退回，争夺4199。',
 '翻牌63，三家各42至189；转牌两家各126至441。河牌筹码未变，赢家亮牌，对家盖牌。',
 '翻牌855，291无人跟注。',
 '翻牌222，双方各267至756；转牌无新增筹码，河牌756无人跟。',
 '翻牌54，两家各66至186。转河底池和后手均未变化。',
 '翻牌60，转牌下注42、加到216、再加到750、全下1398和短码补599到1349。退回49，争夺2800；保留保险另计。',
 '翻牌72，四家各87至420；转河金额未变化，四家亮牌。',
 '翻牌66，下注66、加到198、跟132至462；转牌无新增筹码，河牌462无人跟。',
 '翻牌252，两家各252至756；转牌无新增，河牌两家各258至1272。两人同为7和4两对、T踢脚，平分。',
 '翻牌204，两家各102入转牌408；两家各138入河牌684，河牌无新增。QQ赢牌，鱿鱼另行结算。'
]
VERBS=dict(b='blind',c='call',r='raise',f='fold',x='check',t='bet',a='allin')

def read_route(streets):
    for street,tokens in zip(('preflop','flop','turn','river'),streets):
        for token in tokens.split():
            yield street,token[0],VERBS[token[1]],int(token[2:] or 0)

def check_pot(route,ante,pot):
    totals=collections.defaultdict(lambda:collections.defaultdict(int))
    for street,seat,verb,amount in route:
        if verb in ('raise','allin'):
            totals[street][seat]=amount
        elif verb in ('blind','call','bet'):
            totals[street][seat]+=amount
    result=ante
    for amounts in totals.values():
        values=sorted(amounts.values(),reverse=True)+[0]
        result+=sum(values)-max(0,values[0]-values[1])
    return result==pot,result

with sqlite3.connect('poker.sqlite') as db:
    db.execute('PRAGMA foreign_keys=ON')
    ids={}
    for seat,name in NAMES.items():
        db.execute('INSERT INTO players(display_name) VALUES(?) ON CONFLICT DO NOTHING',(name,))
        ids[seat],=db.execute('SELECT player_id FROM players WHERE display_name=?',(name,)).fetchone()
    for index,(stamp,button,board,pot,winners,*streets) in enumerate(HANDS,1):
        hand=f'shots_20261130_025357_{index:02}'
        route=list(read_route(streets))
        seats={seat for _,seat,_,_ in route}
        ante=len(seats)*3
        ok,derived=check_pot(route,ante,pot)
        assert ok,(index,derived,pot)
        positions={button:'BTN',route[0][1]:'SB',route[1][1]:'BB'}
        result='、'.join(NAMES[seat] for seat in winners)+('平分。' if len(winners)>1 else '胜。')
        notes=f'20261130_025357.zip 首帧 {stamp}。经典鱿鱼，前注共{ante}。'+result+PROOF[index-1]
        db.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET notes=excluded.notes,pot=excluded.pot,board=excluded.board',
                   (hand,'screenshots_025357','3/6',3,6,'783544',None,board,'verified',None,None,pot,1,notes))
        db.execute('DELETE FROM actions WHERE hand_id=?',(hand,))
        db.execute('DELETE FROM hand_players WHERE hand_id=?',(hand,))
        for seat in sorted(seats):
            db.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?)',
                       (hand,ids[seat],CARDS.get(index,{}).get(seat),positions.get(seat),
                        NET.get(index) if seat in winners else None,
                        'showdown' if seat in SHOWDOWNS.get(index,'') else 'recorder'))
        db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                       [(hand,order,ids[seat],street,verb,amt,0,NAMES[seat],verb,None)
                        for order,(street,seat,verb,amt) in enumerate(route,1)])
    db.execute('CREATE TABLE IF NOT EXISTS capture_pending(capture_id TEXT PRIMARY KEY, first_frame TEXT, reason TEXT)')
    db.execute('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)',
               ('20261130_025357_16','031000.jpg','最后一帧031057仅到转牌2♣7♠6♥4♣，底池285；缺后续行动与结算'))

