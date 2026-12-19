import sqlite3
from import_180638 import read_route, derived_pot

BASE=dict(A='先扣',D='hubkin7',E='不要B我嘛',J='提里咖啡好',K='AAA建材wa',
          L='水上大世界',R='戒丶德',T='肥了个大马',U='我不是张若')
# First frame, button, board, contested pot, winner, preflop through river.
HANDS=[
 (2,'182631','R','3c,5c,Qh',222,'L','Ub3 Ab6 Tb6 Jf Lr63 Ef Df Kf Tf Rf Uc60 Ac57','Ux Ax Lt111 Uf Af','',''),
 (3,'182719','U','',174,'L','Ab3 Jb6 Lc6 Ec6 Dr33 Kf Tf Rc33 Uc33 Af Jf La747 Ef Df Rf Uf','','',''),
 (4,'182807','A','2c,Jc,Td,9c,Qd',825,'T','Jb3 Lb6 Ec6 Df Kf Tc6 Rc6 Uf Af Jr48 Lc42 Ec42 Tc42 Rc42',
  'Jt180 Lf Ef Tc180 Rc180','Jx Tx Rx','Jt6 Tc6 Rc6'),
 (5,'182913','J','3s,4d,4c,8d,3d',2802,'U','Lb3 Eb6 Dr36 Kf Tf Rf Ur210 Af Jf Lf Ec204 Df','Ex Ux','Ex Ut327 Ea1158 Uc831',''),
 (6,'183016','L','As,Qc,Qh,Kc,4c',360,'T','Eb3 Db6 Kc6 Tc6 Rf Uf Af Jc6 Lc6 Ef Dr36 Kf Tr156 Jf Lf Dc120','Dx Tx','Dx Tx','Dx Tt54 Df'),
 (7,'183107','E','Jc,2s,Kd',333,'E','Db3 Kb6 Tc6 Rf Uc6 Ac6 Jc6 Lc6 Er93 Df Kf Tf Uf Ac87 Jc87 Lf','Ax Jx Et168 Af Jf','',''),
 (8,'183158','D','6d,Kc,8s,3c,Ks',1803,'T','Kb3 Tb6 Rc6 Uf Af Jf Lc6 Ec6 Dc6 Kc3 Tr81 Rr336 Lf Ef Df Kf Ta1059 Rc540','','',''),
 (9,'183252','K','7c,9d,Jh,7s,3s',576,'A','Tb3 Ub6 Ar33 Jc33 Lc33 Ec33 Df Kf Tf Uc27','Ux At96 Jc96 Lf Ec96 Uc96','Ux Ax Jx Ex','Ux At387 Jf Ef Uf'),
 (10,'183407','T','6c,Qc,Jd,Kd,Ac',1562,'L','Rb3 Ub6 Ac6 Jf Lr63 Er264 Df Kf Tf Rf Uf Af La760 Ec496','','',''),
 (11,'183510','R','6d,8s,Jc,8h,2h',207,'U','Ub3 Ab6 Jc6 Lf Ec6 Dc6 Kc6 Tf Rc6 Uc3 Ax',
  'Ux Ax Jx Ex Dx Kx Rx','Ut69 Ac69 Jf Ef Df Kf Rf','Ut105 Af'),
 (12,'183616','U','Ks,Th,Jh,Qh,4s',687,'L','Ab3 Jb6 Lc6 Ef Dc6 Kc6 Tf Rc6 Uc6 Af Jx','Jx Lt45 Df Kf Rc45 Uc45 Jf','Lx Rx Ux','Lt243 Rc243 Uf'),
 (13,'183716','A','2d,5d,9d,Qh,Jh',1812,'R','Jb3 Lb6 Ec6 Df Kc6 Tf Rr60 Uf Af Jf Lf Er255 Kf Rc195','Et276 Rc276','Et375 Rc354',''),
 (14,'183825','J','2h,9s,4c,Jd',543,'A','Lb3 Eb6 Dc6 Kf Tf Rc6 Uc6 Ar48 Jf Lc45 Ef Df Rc42 Uc42','Lx Rx Ux At156 Lf Rf Uc156','Ux At363 Uf',''),
]
CARDS={
 4:{'T':'8d,9h','J':'Ah,Ad','L':'Kh'},5:{'E':'8c,Tc','U':'Kh,Ks','J':'2d,Td'},
 6:{'T':'Qd,Qs','J':'Js,Th'},8:{'T':'As,Ah','R':'Ad,Qh','E':'Qd'},
 9:{'A':'Kh,Th'},10:{'L':'Ks,As','E':'Ad,Jc'},12:{'L':'9h,Kh'},
 13:{'R':'Ks,Jd','E':'9h,Ts','J':'Qd,9s'}
}
NET={3:133,4:570,6:191,8:906,9:427,12:372}
SHOWDOWN={4:'TRJ',5:'EU',8:'TR',10:'LE',12:'LR',13:'RE'}
NOTES={
 2:'肥了个大马新加入，首轮额外投入6；翻牌222，水上大世界下注111后两家弃牌。',
 3:'翻前加到33后有两家跟，水上大世界全下747收池。屏幕888含超额714；净赢133。',
 4:'翻牌267，下注180两家跟成807。转牌底池不变。河牌6两家跟，825；赢家露8♦9♥顺子，其余有盖牌。',
 5:'翻牌两家过牌，转牌327、全下1158、补831，底池2802。KK收池，保险另计。',
 6:'翻牌360，转牌、河牌起始底池均360。河牌54无人跟。收池后展示QQ四条。',
 7:'翻牌333，下注168使界面上升至501，其余两家弃牌。',
 8:'翻前先加81再加336；全下1059，短码补540，退回183，争夺1803。AA击败AQ。',
 9:'8人前注24，戒丶德等待带入。翻牌192，四家各96成576。转牌过牌，河牌387无人跟。',
 10:'翻前63、264、全下760、补496，争夺1562。AK摊牌胜AJ；保险另计。',
 11:'翻牌69，七家过牌。转牌69一跟成207；河牌105无人跟，屏幕312含退回。',
 12:'翻牌66，三家各45成201；转牌无新增。河牌243一跟，混炸69弃牌；水上大世界亮K♥9♥收池，对家盖牌。',
 13:'翻牌552，双方各276至1104；转牌375和短码跟354，退回21。河牌摊牌，戒丶德一对J胜。同时出现剩最后一条鱿鱼的提示。',
 14:'翻牌231。先扣下注156，另两家弃牌，混炸69补156；转牌起始底池543。先扣下注363，混炸69弃牌，横幅906含退回363。',
}
def no_round_trip(db):
    assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
    assert not db.execute('PRAGMA foreign_key_check').fetchall()

if __name__=='__main__':
 with sqlite3.connect('poker.sqlite') as db:
    db.execute('PRAGMA foreign_keys=ON')
    for i,frame,button,board,pot,winner,*streets in HANDS:
        names={**BASE, 'U':'混炸69'} if i>=9 else BASE
        route=list(read_route(streets))
        roster={seat for _,seat,_,_ in route}
        ante=len(roster)*3
        actual=derived_pot(route,ante)
        assert actual==pot,(i,actual,pot)
        hand=f'shots_20261130_182619_{i:02}'
        notes=f'首帧{frame}。3/6经典鱿鱼，前注共{ante}。{names[winner]}胜。'+NOTES[i]
        db.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET pot=excluded.pot,notes=excluded.notes,board=excluded.board',
                   (hand,'screenshots_182619','3/6',3,6,'445128',None,board or None,'verified',None,None,pot,1,notes))
        db.execute('DELETE FROM actions WHERE hand_id=?',(hand,))
        db.execute('DELETE FROM hand_players WHERE hand_id=?',(hand,))
        ids={}
        for seat in sorted(roster):
            name=names[seat]
            db.execute('INSERT OR IGNORE INTO players(display_name) VALUES(?)',(name,))
            ids[seat],=db.execute('SELECT player_id FROM players WHERE display_name=?',(name,)).fetchone()
            position='SB' if seat==route[0][1] else 'BB' if seat==route[1][1] else 'BTN' if seat==button else None
            db.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?)',
                       (hand,ids[seat],CARDS.get(i,{}).get(seat),position,NET.get(i) if seat==winner else None,
                        'showdown' if seat in SHOWDOWN.get(i,'') else 'recorder'))
        db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                       [(hand,j,ids[seat],street,verb,amt,0,'缇里咖啡金' if seat=='J' else names[seat],verb,None)
                        for j,(street,seat,verb,amt) in enumerate(route,1)])
    db.executemany('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)',[
        ('20261130_182619_01','182619.jpg','开头只拍到摊牌与保险结算，缺前序行动。'),
        ('20261130_182619_15','183925.jpg','末手在7♦8♥7♥翻牌圈退出牌桌，只看到下注174，后续与结算缺失。'),
    ])
    no_round_trip(db)

