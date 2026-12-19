import collections
import sqlite3

SEATS = dict(A='那只能学习', B='诈唬女王', D='肥了个大马', E='混炸69',
             F='洲洲赢赢', G='我的哪哪很', I='GG水上', J='奶茶你泡不', K='茜老师')
# Each row contains the first frame, button, board, contested pot, winner and four streets.
HANDS = [
 ('022129','F','Qd,Jh,Jc,8s,As',171,'K',
  'Eb3 Db6 Kc6 Bc6 Af If Jf Gc6 Ff Ec3 Dx','Ex Dx Kx Bx Gx','Ex Dx Kt57 Bc57 Gf Ef Df','Kx Bx'),
 ('022232','E','2d,8s,9c,6c',543,'E',
  'Db3 Kb6 Bf Af Ic6 Jr63 Gc63 Ff Ec63 Df Kf If','Jt156 Gf Ec156','Jx Et273 Jf',''),
 ('022326','D','3c,8c,8s,Kh',252,'J',
  'Kb3 Bb6 Ac6 Ic6 Jr72 Gf Ff Ef Df Kf Bf Ac66 Ic66','Ax Ix Jx','Ax Ix Jt126 Af If',''),
 ('022429','K','4s,Kd,6c,6d,Qc',63,'G',
  'Bb3 Ab6 Ic6 Jc6 Gc6 Ff Ef Df Kc6 Bc3 Ax','Bx Ax Ix Jx Gx Kx','Bx Ax Ix Jx Gx Kx','Bx Ax Ix Jx Gt63 Kf Bf Af If Jf'),
 ('022535','B','8d,Qs,Tc,9d,7h',360,'F',
  'Ab3 Ib6 Jf Gc6 Fc6 Ec6 Df Kc6 Bf Af Ix','Ix Gx Fx Ex Kt60 If Gf Fc60 Ef','Fx Kx','Ft90 Kc90'),
 ('022620','A','5s,Ks,Jd',261,'I',
  'Ib3 Jb6 Gc6 Fc6 Ec6 Df Kc6 Bf Ac6 Ir54 Jf Gc48 Ff Ec48 Kf Ac48','It132 Gf Ef Af','',''),
 ('022702','I','7d,Ac,2d,4h',909,'A',
  'Jb3 Gb6 Ff Ef Dc6 Kf Br54 Ac54 Ic54 Jc51 Gf Dc48','Jx Dx Bx At303 Ic303 Jf Df Bf','At1092 If',''),
 ('022759','J','Ac,Qc,4c,9c,8h',2997,'I',
  'Gb3 Fb6 Ef Df Kc6 Br54 Af Ic54 Jc54 Gc51 Ff Kc48','Gx Kx Bt204 Ia830 Jc830 Gf Kc830 Bf','Kx Jx','Kx Jx'),
 ('022856','G','8s,7c,2c,9c,Kh',153,'G',
  'Fb3 Eb6 Df Kf Bf Ac6 If Jf Gc6 Fc3 Ex','Fx Ex Ax Gt51 Ff Ef Ac51','Ax Gx','Ax Gt153 Af'),
 ('022947','F','Ks,Td,4s,8d,Js',3314,'J',
  'Eb3 Db6 Kc6 Bc6 Ac6 If Jc6 Gc6 Fr54 Ef Dr168 Kf Bc162 Af Jc162 Gf Fc114',
  'Dx Bx Jt360 Fc360 Df Bc360','Bx Ja757 Fc757 Bf',''),
 ('023120','E','6c,Ks,Kd,9h,5c',300,'E',
  'Db3 Kb6 Bf Ac6 Ir54 Jf Gc54 Ff Ec54 Df Kc48 Ac48','Kx Ax Ix Gx Ex','Kx Ax Ix Gx Ex','Kx Ax Ix Gx Et360 Kf Af If Gf'),
 ('023217','D','6h,Qc,3c,7d,3s',639,'A',
  'Kb3 Bb6 Ac6 Ic6 Jc6 Gf Fr48 Ef Df Kc45 Bf Ac42 Ic42 Jc42','Kx Ax Ix Jx Ft183 Kf Ac183 If Jf','Ax Fx','At321 Ff'),
 ('023314','K','7d,7c,8c,As,7h',600,'F',
  'Bb3 Ab6 If Jf Gc6 Fc6 Ec6 Dr66 Kf Bf Af Gc60 Fc60 Ec60','Gx Fx Ex Dx','Gx Ft150 Ef Dc150 Gf','Ft402 Df'),
 ('023426','B','3c,Kh,Ac,Qd,9d',126,'I',
  'Ab3 Ib6 Jf Gc6 Ff Ef Df Kf Bf Af Ix','Ix Gx','It42 Gc42','It84 Gf'),
]

CARDS = {
 1: {'K':'3s,Qs'}, 2: {'F':'2c,7h'}, 4: {'F':'6s'},
 5: {'F':'6h,6c'}, 8: {'I':'5c,Tc','K':'4d,4s','B':'7c'},
 9: {'F':'9d'}, 10: {'J':'6h,Kh','F':'Jd,Qc','B':'Jc'},
 11: {'G':'5d'}, 12: {'D':'3d,Qs','A':'3h'},
 13: {'F':'4c,3c','A':'7s'},
}
NET = {1:100,3:170,5:191,6:197,7:531,8:2092,10:1847,12:387,13:363,14:72}
PROOF = {
 1:'首帧前的投入由位置和底池复原。翻牌57到转牌仍57；转牌双方各57成171；河牌无人再付，茜老师亮牌并显示+100，对家盖牌。',
 2:'翻牌231，双方各付156后转牌543；转牌下注273未跟，屏幕816含这一笔。',
 3:'翻牌252到转牌仍252。转牌下注126后两家弃牌。',
 4:'翻牌、转牌及河牌起始底池均63，河牌63无人跟注。洲洲赢赢展示的一张底牌来自已弃牌座位。',
 5:'翻牌60，两家各付60成180；转牌无新增投入，河牌两家各90，由后手和收池复原。赢家亮牌，对手盖牌。',
 6:'翻牌261，下注132后全弃。',
 7:'翻牌303，双方各付303成909；转牌1092未跟。',
 8:'翻牌303，下注204后有三家各投入830。下注204者弃牌；转牌和河牌底池均为2997，仍能行动的两家过牌。茜老师亮44，奶茶你泡不在摊牌时盖牌，赢家亮同花。',
 9:'翻牌51，双方各51成153；转牌无新增投入，河牌下注153无人跟。',
 10:'翻牌720，三家各付360成1800；转牌全下757获一人跟注，第三家弃牌。',
 11:'翻牌至河牌起始底池均300；河牌360无人跟。',
 12:'翻牌273，两家各183成639；转牌无新增投入，河牌321无人跟。',
 13:'翻牌底池300；转牌两家各150成600；河牌402无人跟。7♠为已弃牌座位后来展示的底牌。',
 14:'翻牌42，转牌双方各42成126；河牌84无人跟注。',
}

def get_route(streets):
    verbs = dict(b='blind',c='call',r='raise',f='fold',x='check',t='bet',a='allin')
    for street, tokens in zip(('preflop','flop','turn','river'), streets):
        for token in tokens.split():
            yield street,token[0],verbs[token[1]],int(token[2:] or 0)

def check_pot(route, pot):
    totals=collections.defaultdict(lambda:collections.defaultdict(int))
    for street,seat,verb,amount in route:
        if verb in ('raise','allin'):
            totals[street][seat]=amount
        elif verb in ('blind','call','bet'):
            totals[street][seat]+=amount
    reconstructed=27
    for amounts in totals.values():
        ladder=sorted(amounts.values(),reverse=True)+[0]
        reconstructed+=sum(ladder)-max(0,ladder[0]-ladder[1])
    assert reconstructed==pot,(reconstructed,pot)

with sqlite3.connect('poker.sqlite') as db:
    db.execute('PRAGMA foreign_keys=ON')
    ids={}
    for seat,name in SEATS.items():
        db.execute('INSERT INTO players(display_name) VALUES(?) ON CONFLICT DO NOTHING',(name,))
        ids[seat],=db.execute('SELECT player_id FROM players WHERE display_name=?',(name,)).fetchone()
    for index,(stamp,button,board,pot,winner,*streets) in enumerate(HANDS,1):
        hand=f'shots_20261130_022129_{index:02}'
        route=list(get_route(streets))
        assert {seat for _,seat,_,_ in route}==set(SEATS)
        check_pot(route,pot)
        notes=f'20261130_022129.zip 首帧 {stamp}。九人经典鱿鱼局；前注27。{SEATS[winner]}胜。{PROOF[index]}'
        db.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET notes=excluded.notes,pot=excluded.pot,board=excluded.board',
                   (hand,'screenshots_022129','3/6',3,6,'712659',None,board,'verified',None,None,pot,1,notes))
        db.execute('DELETE FROM actions WHERE hand_id=?',(hand,))
        db.execute('DELETE FROM hand_players WHERE hand_id=?',(hand,))
        for seat,player_id in ids.items():
            position='BTN' if seat==button else 'SB' if seat==route[0][1] else 'BB' if seat==route[1][1] else None
            showdown=(index,seat) in {(1,'K'),(5,'F'),(8,'I'),(8,'K'),(10,'J'),(10,'F')}
            db.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?)',
                       (hand,player_id,CARDS.get(index,{}).get(seat),position,NET.get(index) if seat==winner else None,'showdown' if showdown else 'recorder'))
        db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                       [(hand,order,ids[seat],street,verb,amount,0,SEATS[seat],verb,None)
                        for order,(street,seat,verb,amount) in enumerate(route,1)])
    db.execute('CREATE TABLE IF NOT EXISTS capture_pending(capture_id TEXT PRIMARY KEY, first_frame TEXT, reason TEXT)')
    db.execute('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)',
               ('20261130_022129_15','023502.jpg','只拍到下一手开局，缺后续行动及结算'))

