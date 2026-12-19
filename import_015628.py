import sqlite3

names = dict(A='那只能学习', B='诈唬女王', C='you特么挂', D='肥了个大马',
             E='混炸69', F='洲洲赢赢', G='我的哪哪很', I='黑财神发威', J='奶茶你泡不', K='茜老师')
# One token per action, in seat order. Calls are additional chips; raises are totals.
# B denotes a blind or a separate forced post. Board and pot describe the contested pot.
hands = [
 ('015628','I','GF','Kd,Tc,2d',648,'E',630-264-3,
  'Gb3 Fb6 Ec6 Df Br48 Af Ic48 Gf Fc42 Er264 Bc216 If Ff','Eb324 Bf','','',''),
 ('015713','G','FE','Ah,Qc,Js,6d,2c',252,'A',131,
  'Fb3 Eb6 Df Bf Ac6 If Gc6 Ff Ex','Ex Ab21 Gc21 Ef','Ab84 Gc84','Ab252 Gf',''),
 ('015752','F','ED','7s,8s,4h,As,8h',369,'F',190,
  'Eb3 Db6 Cc6 Bf Af Ic6 Gf Fc6 Ef Dx','Dx Cx Ix Fb36 Df Cc36 If','Cx Fb123 Cc123','Cx Fb249 Cf',''),
 ('015840','E','DC','2c,9d,Tc,7s,Jh',2085,'I',924,
  'Db3 Cb6 Bf Af Ir48 Gf Ff Ef Df Cc42','Cx Ib63 Cr231 Ir1014 Cc750','','','I:Qd,Qs C:3s,3h D:8s,Jc'),
 ('015958','D','BA','',195,'G',112,
  'Bb3 Ab6 Ic6 Jc6 Gc6 Fr75 Ef Df Bf Af If Jf Ga1098 Ff','','','','F:Ad,4d'),
 ('020034','B','AI','Kh,Ks,9h',423,'E',216,
  'Ab3 Ib6 Jf Gc6 Fr51 Er192 Df Bf Af If Gf Fc141','Fx Eb213 Ff','','','F:Qd,Jh E:As'),
 ('020125','A','IJ','4h,8c,9d,Kc,Jc',768,'F',408,
  'Ib3 Jb6 Gc6 Fr51 Ec51 Df Bc51 Af If Jf Gf','Fb96 Ef Bc96','Fb192 Bc192','Fa2063 Bf','F:8s'),
 ('020216','I','JG','2s,6h,Js,Kd,7s',1224,'E',720,
  'Jb3 Gb6 Fr54 Ec54 Df Bc54 Af If Jf Gc48','Gx Fb123 Ec123 Bf Gc123','Gx Fx Eb306 Gf Fc306','Fx Ex','E:Ac,Kh F:Ah,Jh'),
 ('020307','J','GF','',252,'J',176,
  'Gb3 Fb6 Kb6 Ec6 Dc6 Kx Br66 Af Ic66 Jr369 Gf Ff Ef Df Kf Bf If','','','',''),
 ('020346','G','FE','4s,7s,Kc,9s',123,'F',315,
  'Fb3 Eb6 Df Kc6 Bf Af If Jf Gc6 Fc3 Ex','Fb36 Ef Kf Gc36','Fb63 Gf','','F:7d,2c'),
]
evidence = [
 '首帧已开到48；按钮跟48，大盲补42；混炸69加到264，诈唬女王补216。翻牌648，324无人跟。',
 '翻牌42→84；转牌双方各84进入河牌252。河牌那只能学习筹码减少252，按钮筹码未变并弃牌；界面总计504含未跟河牌下注252。',
 '翻牌51，两家各付36成123；转牌各付123成369。河牌249无人跟。',
 '翻牌123。下注63、加到231、再加到1014；大盲剩余750全下跟注，其本街总投入981，超额33退回，争夺2085。QQ胜，录屏出现鱿鱼结算动画；显示+924，可能含保险等池外差额。',
 '界面1218含超过上一档投入75的退回额1023；按投入重建底池195。赢家筹码1213倒推净+112。',
 '翻牌423，213无人跟。混炸69展示一张A♠，另一张未知。',
 '翻牌192，两人各96进入转牌384；两人各192进入河牌768。河牌全下2063无人跟。',
 '翻牌243，三家各付123入转牌612；转牌两家各付306入河牌1224。河牌没有新增筹码，两人摊牌。',
 '茜老师入局后首帧已经额外投入6，标为已显示的强制投入，具体平台类型未确认。按钮加到369后全桌弃牌；显示555含超过上一档投入66的退回额303，按投入重建底池252，净+176。',
 '翻牌51，36一注一跟入转牌123；转牌63无人跟，7♦2♣收池显示+75，随后另显示27o奖励+240，合净+315。',
]
def parse(token):
    verbs = {'b':'blind','c':'call','r':'raise','a':'allin','f':'fold','x':'check','B':'bet'}
    seat, verb, amount = token[0], token[1], int(token[2:] or 0)
    return seat, 'bet' if verb == 'b' else verbs[verb], amount

with sqlite3.connect('poker.sqlite') as db:
    db.execute('PRAGMA foreign_keys=ON')
    for index, (stamp, button, blinds, board, pot, winner, net, pre, flop, turn, river, cards) in enumerate(hands):
        hand = f'shots_20261130_015628_{index+1:02}'
        exposed = dict(part.split(':') for part in cards.split())
        route = []
        for street, tokens in zip(('preflop','flop','turn','river'),(pre,flop,turn,river)):
            for token in tokens.split():
                seat, action, amount = parse(token)
                if street == 'preflop' and token[1]=='b':
                    action = 'blind'
                route.append((street,seat,action,amount))
        roster = {seat for _,seat,_,_ in route}
        position = {button:'BTN', blinds[0]:'SB', blinds[1]:'BB'}
        notes = f'20261130_015628.zip 采集帧 {stamp} 起。{len(roster)} 人，经典鱿鱼局。'
        notes += names[winner]+'胜。'+evidence[index]
        db.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE SET notes=excluded.notes,pot=excluded.pot',
                   (hand,'screenshots_015628','3/6',3,6,'712659',None,board or None,'verified',None,None,pot,1,notes))
        db.execute('DELETE FROM actions WHERE hand_id=?',(hand,))
        db.execute('DELETE FROM hand_players WHERE hand_id=?',(hand,))
        ids = {}
        for seat in sorted(roster):
            name = names[seat]
            db.execute('INSERT INTO players(display_name) VALUES(?) ON CONFLICT DO NOTHING',(name,))
            ids[seat], = db.execute('SELECT player_id FROM players WHERE display_name=?',(name,)).fetchone()
            role = 'showdown' if index in (3,7) and seat in ('IC' if index==3 else 'EF') else 'recorder'
            db.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?)',
                       (hand,ids[seat],exposed.get(seat),position.get(seat),net if seat == winner else None,role))
        db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                       [(hand,order,ids[seat],street,action,amt,0,names[seat],action,None)
                        for order,(street,seat,action,amt) in enumerate(route,1)])

