import collections
import sqlite3

NAMES=dict(J='诈唬女王',L='我是粥润花',E='提里咖啡好',D='陈家旺AAAk',
           K='打睡着了怎',T='今晚还是杀',R='朱莉咖啡',U='Ucguvuvjw',A='aaunii',Y='友钱2')
# Frame, button, board, pot after returns, winner, and actions by street.
HANDS=[
 (2,'180708','J','Jd,7h,4h,As',254,'J','Lb2 Eb4 Df Kc4 Tc4 Rf Uf Yf Jr40 Lf Ef Kc36 Tf','Kx Jt64 Kc64','Kx Jt254 Kf',''),
 (3,'180744','L','7c,8d,5d,2s',120,'U','Eb2 Db4 Kf Tc4 Rf Uc4 Yf Jf Lf Ec2 Dx','Ex Dx Tx Ut34 Ef Df Tc34','Tx Ut120 Tf',''),
 (4,'180826','E','7h,8d,Jc',952,'L','Db2 Kb4 Tf Rf Uc4 Yf Jr54 Lc54 Ef Df Kf Uc50','Ux Jx Lt136 Ur374 Jf La1158 Uf','',''),
 (5,'180944','D','8s,6h,Kc,3h,Ks',440,'E','Kb2 Tb4 Rc4 Uc4 Af Jf Lc4 Ec4 Dr46 Kf Tf Rf Uf Lc42 Ec42','Lx Ex Dx','Lx Ex Dx','Lx Ex Dt126 Lf Ec126'),
 (6,'181056','K','8c,Ac,Qh',218,'J','Tb2 Rb4 Uf Af Jr60 Lf Ef Dc60 Kf Tf Rc56','Rx Jt110 Df Rf','',''),
 (7,'181132','T','As,Qs,3s',56,'D','Rb2 Ub4 Af Jc4 Lf Ef Dc4 Kf Tc4 Rc2 Ux','Rx Ux Jx Dt38 Tf Rf Uf Jf','',''),
 (8,'181208','R','Ah,6c,Tc,As,2c',840,'L','Up20 Ap20 Jp20 Lp20 Ep20 Dp20 Kp20 Tp20 Rp20','Ux Ax Jx Lt120 Ef Df Kf Tf Rf Uf Af Jc120','Jx Lt210 Jc210','Jx Lt1260 Jf'),
 (9,'181314','U','Ah,Kc,Ks,Ad',60,'R','Ab2 Jb4 Lc4 Ef Dc4 Kf Tf Rc4 Uc4 Ac2 Jx','Ax Jx Lx Dx Rx Ux','Ax Jx Lx Dx Rt60 Uf Af Jf Lf Df',''),
 (10,'181420','A','Ah,Th,Kh,7s,7c',1110,'E','Jb2 Lb4 Ec4 Dr38 Kf Tr120 Rf Uc120 Af Jf Lf Ec116 Df','Et150 Ta335 Uf Ec185','',''),
 (11,'181532','J','Jd,8c,6s,4c,Ts',2694,'T','Lb2 Eb4 Df Kf Tc4 Rf Ur54 Af Jf Lf Ef Tc50','Tx Ut100 Tc100','Tx Ut350 Tr1054 Uc704','Tx Ua118 Tc118'),
 (12,'181659','L','As,Ad,Qd,Jh,5c',790,'L','Eb2 Db4 Kc4 Tf Rf Ac4 Jf Lr54 Ec52 Df Kf Ac50','Ex Ax Lt136 Ef Aa294 Lc158','',''),
 (13,'181808','E','Ad,Ks,Js,3c,Jc',2102,'J','Dp20 Kp20 Tp20 Rp20 Up20 Ap20 Jp20 Lp20 Ep20','Dx Kx Tx Rx Ut120 Af Jc120 Lf Ef Df Kf Tf Rf','Ua3860 Jc841',''),
 (14,'181914','D','',42,'L','Kb2 Tb4 Rf Uf Af Jf Lr74 Ef Df Kf Tf','','',''),
 (15,'181941','K','',208,'K','Tb2 Rb4 Uc4 Af Jr54 Lf Ec54 Df Kr194 Tf Rf Uf Jf Ef','','',''),
 (16,'182017','T','7c,4h,6s,Kh,Qd',458,'T','Rb2 Ub4 Af Jf Lf Ef Dc4 Kf Tr38 Rf Uc34 Dc34','Ux Dx Tx','Ut102 Dc102 Tc102','Ux Dx Tx'),
 (17,'182105','R','4h,Qd,2h',222,'U','Ub2 Ab4 Jc4 Lf Ef Df Kf Tf Rf Ur62 Ac58 Jc58','Ut112 Af Jf','',''),
 (18,'182144','U','7c,4d,8s,Th,Qc',1578,'U','Ab2 Jb4 Lr50 Ef Df Kf Tf Rf Uc50 Ac48 Jf','Ax Lx Ux','At114 Lc114 Uc114','Ax Lx Ut356 Ac334 Lc356'),
 (19,'182308','J','Ts,5s,Js,6d',130,'J','Lb2 Eb4 Df Kf Tf Rf Ur46 Jc46 Lf Ef','Ux Jx','Ux Jt88 Uf',''),
]
CARDS={
 5:{'D':'Td,4c','E':'4s,3s'},10:{'T':'9d,9h','E':'Td,Ad','D':'Ac,Qh'},
 11:{'T':'Js,Ac','U':'Kh,Ah'},12:{'L':'Qh,Kc','A':'9s,9d'},
 13:{'U':'Qd,7h','J':'Qs,Ah'},16:{'T':'Js,Kc','D':'5d,Kd','U':'Qh,8h'},18:{'U':'Ts,Qh'}
}
NET={2:138,3:74,5:252,8:478,9:50,10:507,11:1352,12:426,14:37,16:302,17:149,19:76}
SHOWDOWN={5:'DE',10:'ET',11:'TU',12:'LA',13:'UJ',16:'TDU',18:'ULA'}
NOTES={
 4:'翻牌136、加到374、全下1158，跟注方弃牌。超额784退回，从204重建争夺952。',
 8:'炸弹底池，九人各强制投入20，无普通翻前行动。翻牌双方各120至420，转牌各210至840。河牌1260无人跟。',
 10:'翻牌底池440，下注150后短码全下335、原下注者补185，争夺1110。亮牌及保险画面分开记录。',
 11:'翻牌150，100一跟后350；转牌350下注、加到1054、跟704；河牌118全下获跟。底池2694。',
 12:'座位Ucguvuvjw等待带入，八人前注32。翻牌底池202，136首注后短码全下294、补158。',
 13:'炸弹底池，九人各20。翻牌120一跟；转牌一人全下3860，另一人余841并跟入，超额3019退回。',
 14:'前注与盲注共42，唯一的翻前加注74无人跟，画面显示净赢37。',
 18:'翻牌190，转牌三家各114成532。河牌356，两人分别跟334和356。aaunii归零，低位玩家后手由2385变2029；两家盖牌，Ucguvuvjw亮QT收池。收池后筹码另有差额，净值未确认。',
}
VERBS=dict(b='blind',p='post',r='raise',c='call',x='check',f='fold',t='bet',a='allin')

def read_route(streets):
    for street, tokens in zip(('preflop','flop','turn','river'),streets):
        for token in tokens.split():
            yield street,token[0],VERBS[token[1]],int(token[2:] or 0)

def derived_pot(route,ante):
    amounts=collections.defaultdict(lambda:collections.defaultdict(int))
    for street,seat,action,amount in route:
        if action in ('raise','allin'):
            amounts[street][seat]=amount
        elif action in ('call','bet','blind','post'):
            amounts[street][seat]+=amount
    result=ante
    for contributions in amounts.values():
        ordered=sorted(contributions.values(),reverse=True)+[0]
        result+=sum(ordered)-(ordered[0]-ordered[1])
    return result

if __name__=='__main__':
    with sqlite3.connect('poker.sqlite') as db:
        db.execute('PRAGMA foreign_keys=ON')
        ids={}
        for seat,name in NAMES.items():
            db.execute('INSERT OR IGNORE INTO players(display_name) VALUES (?)',(name,))
            ids[seat],=db.execute('SELECT player_id FROM players WHERE display_name=?',(name,)).fetchone()
        for index,frame,button,board,pot,winner,*streets in HANDS:
            route=list(read_route(streets))
            roster={seat for _,seat,_,_ in route}
            bomb=route[0][2]=='post'
            ante=0 if bomb else len(roster)*4
            audited_pot = ante + 6 if index == 14 else derived_pot(route,ante)
            assert audited_pot==pot,(index,audited_pot,pot)
            hand=f'shots_20261130_180638_{index:02}'
            note=f'首帧 {frame}。房间993050，普通局。'+(f'普通前注共{ante}。' if not bomb else '')
            note+=NAMES[winner]+'胜。'+NOTES.get(index,'沿截图的逐街底池、后手和行动标签核对。')
            db.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET pot=excluded.pot,board=excluded.board,notes=excluded.notes',
                       (hand,'screenshots_180638','2/4',2,4,'993050',None,board or None,'verified',None,None,pot,0,note))
            db.execute('DELETE FROM actions WHERE hand_id=?',(hand,))
            db.execute('DELETE FROM hand_players WHERE hand_id=?',(hand,))
            for seat in sorted(roster):
                position='BTN' if seat==button else None
                if not bomb:
                    position='SB' if seat==route[0][1] else 'BB' if seat==route[1][1] else position
                db.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?)',
                           (hand,ids[seat],CARDS.get(index,{}).get(seat),position,NET.get(index) if seat==winner else None,
                            'showdown' if seat in SHOWDOWN.get(index,'') else 'recorder'))
            db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                           [(hand,order,ids[seat],street,action,amount,0,NAMES[seat],action,None)
                            for order,(street,seat,action,amount) in enumerate(route,1)])
        db.executemany('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)',[
            ('20261130_180638_01','180638.jpg','首帧已到翻牌，缺翻前行动。'),
            ('20261130_180638_20','182356.jpg','炸弹底池180，三街无下注。最后一帧止于摊牌派奖动画，完整获奖名单或派奖值未确认。'),
        ])

