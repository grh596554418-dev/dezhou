import sqlite3

HAND = 'shots_20261130_010039_01'
PLAYERS = [
    ('轻风半侠','BTN','Qs,Td',322,'showdown'),
    ('Busyman玲','SB',None,None,'recorder'),
    ('莊Money','BB','Ks,Ad',None,'showdown'),
    ('38D的捏捏','UTG',None,None,'recorder'),
    ('人民选举代','UTG+1',None,None,'recorder'),
    ('我要发疯44','UTG+2','Qc',None,'recorder'),
    ('Joker的丑','LJ',None,None,'recorder'),
    ('洲洲赢赢','HJ',None,None,'recorder'),
    ('许晓女王','CO',None,None,'recorder'),
]
ACTIONS = [
    (1,'blind',3),(2,'blind',6),(3,'fold',None),(4,'call',6),
    (5,'fold',None),(6,'fold',None),(7,'fold',None),(8,'raise',54),
    (0,'allin',252),(1,'fold',None),(2,'call',246),(4,'fold',None),(8,'fold',None),
]

with sqlite3.connect('poker.sqlite') as db:
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING',
        (HAND,'screenshots_verified','3/6',3,6,'522346',None,'2h,Qh,9c,6c,Qd',
         'verified',None,None,594,1,'首帧 2026-11-30 01:00:39，时间为采集时间。'
         '前注合计27；盲注、首轮行动按座次和首帧状态核对。按钮翻前全下252，大盲补246，'
         '其余弃牌，公共牌发完后按钮以三条Q胜，显示+322。'))
    ids = []
    for name, position, cards, net, role in PLAYERS:
        db.execute('INSERT INTO players(display_name) VALUES(?) ON CONFLICT DO NOTHING',(name,))
        player_id, = db.execute('SELECT player_id FROM players WHERE display_name=?',(name,)).fetchone()
        ids.append(player_id)
        db.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING',
                   (HAND,player_id,cards,position,net,role))
    for order,(seat,action,amount) in enumerate(ACTIONS,1):
        db.execute('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING',
                   (HAND,order,ids[seat],'preflop',action,amount,0,PLAYERS[seat][0],action,None))
