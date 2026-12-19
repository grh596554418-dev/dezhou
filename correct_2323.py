import sqlite3
hand = 'vid_0329_002'
route = [
 ('preflop','GG水上','blind',3),('preflop','顺风顺水顺','blind',6),
 ('preflop','人民选举代','fold',0),('preflop','hitcard','call',6),
 ('preflop','3kiiit','call',6),('preflop','小黑牙膏','fold',0),
 ('preflop','失去的','call',6),('preflop','我不要抓kk','call',6),
 ('preflop','香蕉f','raise',168),('preflop','GG水上','fold',0),
 ('preflop','顺风顺水顺','fold',0),('preflop','hitcard','fold',0),
 ('preflop','3kiiit','fold',0),('preflop','失去的','call',162),
 ('preflop','我不要抓kk','fold',0),
 ('flop','失去的','check',0),('flop','香蕉f','check',0),
 ('turn','失去的','check',0),('turn','香蕉f','check',0),
 ('river','失去的','check',0),('river','香蕉f','bet',261),
 ('river','失去的','call',261),
]
notes = ('2026-11-29 03:29局H1，2323.zip 六张截图复核。前注27，按钮香蕉f翻前加注到168。'
         '首帧底池228，失去的筹码831→669，补跟162；其余弃牌。翻牌底池390，转牌和河牌起始底池仍390，'
         '依两人座次及无筹码变化复原翻牌和转牌双方过牌。河牌失去的过牌，香蕉f下注261，失去的筹码669→408，'
         '跟注261后盖牌。香蕉f亮K♦A♦胜 +462。底池912，抽水18，实收894。鱿鱼5→5。')
with sqlite3.connect('poker.sqlite') as db:
    db.execute('PRAGMA foreign_keys=ON')
    ids = dict(db.execute('SELECT display_name,player_id FROM players'))
    db.execute('UPDATE hands SET notes=? WHERE hand_id=?',(notes,hand))
    db.execute('DELETE FROM actions WHERE hand_id=?',(hand,))
    db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                   [(hand,i,ids[name],street,verb,amount,0,name,verb,None)
                    for i,(street,name,verb,amount) in enumerate(route,1)])
