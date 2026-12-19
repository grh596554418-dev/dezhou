import sqlite3
hand='shots_20261130_222306_01'
route=[
 ('湖南杀猪粉','blind',3),('提里咖啡好','blind',6),('小黑牙膏','fold',0),
 ('奶茶你泡不','raise',51),('云雀eva','raise',186),('hubkin7','fold',0),
 ('猪扒包头','fold',0),('湖南杀猪粉','raise',489),('提里咖啡好','fold',0),
 ('奶茶你泡不','fold',0),('云雀eva','allin',2205),('湖南杀猪粉','call',1716),
]
cards={'湖南杀猪粉':'Ac,Kc','云雀eva':'Kd,Kh','奶茶你泡不':'Ad','hubkin7':'8h'}
positions={'湖南杀猪粉':'SB','提里咖啡好':'BB','猪扒包头':'BTN'}
notes=('原截图222306–222336，七人前注21。首帧已到翻前：按座次、加注标签和底池267复原51、186及弃牌。'
       '湖南杀猪粉再加到489，底池753。云雀eva全下2205，湖南杀猪粉补1716跟注。'
       '底池4488=21+51+6+2205×2。云雀eva KK胜 A♣K♣，保险另计，个人净值未确认。鱿鱼4→4。')
assert 21+51+6+2205+489+1716==4488
with sqlite3.connect('poker.sqlite') as db:
 db.execute('PRAGMA foreign_keys=ON')
 db.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING',
            (hand,'screenshots_222306','3/6',3,6,'906937',None,'Jh,8c,4s,4d,6h','verified',None,None,4488,1,notes))
 ids={}
 for name,_,_ in route:
  if name in ids: continue
  db.execute('INSERT OR IGNORE INTO players(display_name) VALUES(?)',(name,))
  ids[name],=db.execute('SELECT player_id FROM players WHERE display_name=?',(name,)).fetchone()
  db.execute('INSERT OR IGNORE INTO hand_players VALUES(?,?,?,?,?,?)',
             (hand,ids[name],cards.get(name),positions.get(name),None,'showdown' if name in ('湖南杀猪粉','云雀eva') else 'recorder'))
 db.executemany('INSERT OR IGNORE INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                [(hand,i,ids[n],'preflop',a,m,0,n,a,None) for i,(n,a,m) in enumerate(route,1)])
 db.execute('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)',
            ('20261130_222306_02','222339.jpg','下一手只录到翻前，最后一帧222342，缺后续行动及结算。'))
