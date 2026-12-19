import sqlite3
from collections import defaultdict

DB='poker.sqlite'
def route_from(streets,names):
    verbs=dict(b='blind',c='call',r='raise',a='allin',t='bet',f='fold',x='check')
    return [(street,names[t[0]],verbs[t[1]],int(t[2:] or 0))
            for street,group in zip(('preflop','flop','turn','river'),streets) for t in group.split()]

def replace_route(db,hand,route):
    ids=dict(db.execute('SELECT display_name,player_id FROM players'))
    db.execute('DELETE FROM actions WHERE hand_id=?',(hand,))
    db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
        [(hand,i,ids[name],street,verb,amount,0,name,verb,None)
         for i,(street,name,verb,amount) in enumerate(route,1)])

def current_route(db,hand):
    return [tuple(r) for r in db.execute('SELECT street,display_name,action,coalesce(amount,0) FROM actions JOIN players USING(player_id) WHERE hand_id=? ORDER BY record_order',(hand,))]

def record_proof(db,hand,pot,proof,board=None):
    db.execute('UPDATE hands SET pot=?,notes=?,board=coalesce(?,board) WHERE hand_id=?',(pot,proof,board,hand))

def add_new(db,hand,room,board,pot,button,route,cards,net,proof):
    db.execute('INSERT OR IGNORE INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
               (hand,'screenshots_historical','3/6',3,6,room,None,board,'verified',None,None,pot,1,proof))
    record_proof(db,hand,pot,proof,board)
    roster={row[1] for row in route}
    ids=dict(db.execute('SELECT display_name,player_id FROM players'))
    for player in roster:
        position='BTN' if player==button else 'SB' if route[0][1]==player else 'BB' if route[1][1]==player else None
        db.execute('INSERT OR REPLACE INTO hand_players VALUES(?,?,?,?,?,?)',
                   (hand,ids[player],cards.get(player),position,net.get(player),'showdown' if player in cards else 'recorder'))
    replace_route(db,hand,route)

A=dict(A='不要B我嘛',B='哆啦A憎1',C='我不要抓kk',D='我的喇叭很大',E='水上大世界',
       F='混炸69',G='用户Lsfin6',H='香蕉f')
B=dict(A='奶茶你泡不',B='Ysishve',C='顺风顺水顺',D='洲洲赢赢',E='我的喇叭很大',
       F='Jsinsi',G='GG水上',H='小黑牙膏',I='许晓女王')
C=dict(A='菜鸟丶一号',B='小黑牙膏',D='新币担保88',E='占据o',F='我的哪哪很',
       G='奶茶你泡不',J='天气zzz',K='猪扒包头',L='鱼有鱼命KK')

with sqlite3.connect(DB) as db:
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('BEGIN IMMEDIATE')
    db.execute('PRAGMA defer_foreign_keys=ON')
    db.execute("INSERT OR IGNORE INTO players(display_name) VALUES ('天气zzz')")
    weather,=db.execute("SELECT player_id FROM players WHERE display_name='天气zzz'").fetchone()
    zoom,=db.execute("SELECT player_id FROM players WHERE display_name='Zoom11'").fetchone()
    db.execute("UPDATE hand_players SET player_id=? WHERE hand_id LIKE 'vid_0211_%' AND player_id=?",(weather,zoom))
    db.execute("UPDATE actions SET player_id=? WHERE hand_id LIKE 'vid_0211_%' AND player_id=?",(weather,zoom))
    db.execute("UPDATE hands SET hero_name=NULL,hero_cards=NULL WHERE hand_id LIKE 'vid_0211_%' AND hero_name='Zoom11'")

    corrections={
      'vid_0053_002':(396,'00:54:00–00:54:40。不要B我嘛胜 +205。翻前168，翻牌双方过牌，转牌两家各114至396。河牌下注198由筹码2423→2225与横幅594−396双重核实，混炸69弃牌。鱿鱼4→3。',None),
      'vid_0053_003':(240,'00:54:42–00:55:22。混炸69胜 +161。翻牌水上大世界与用户Lsfin6过牌；混炸69下注240，底池横幅480，二人弃牌，240退回。鱿鱼3→3。',None),
      'vid_0053_007':(408,'00:58:02–00:58:48。用户Lsfin6胜 +213。翻前加到78，另家补72，翻牌底池204；下注102获一跟，转河底池与筹码均未变，双方过牌。赢家A♠T♦，对手盖牌。',None),
      'vid_0053_009':(678,'00:59:42–01:00:40。水上大世界胜 +338。翻前两家跟至217，主池678。翻牌813无人跟、退回；其余公共牌发齐，香蕉f与水上大世界摊牌。保险独立于底池。','4h,4d,6d,9s,2s'),
      'vid_0053_010':(315,'01:00:42–01:01:29。哆啦A憎1胜 +162。香蕉f等待带入，未参加这手。翻牌45、加到135、补90；底池315从翻牌结束一直不变，转河双方过牌。',None),
      'vid_0053_011':(252,'01:01:31–01:02:17。我的喇叭很大胜 +137。翻牌两家各36至126；转牌下注63，随后580全下，对手弃牌。未跟的517退回，争夺252；抽水7。鱿鱼1→0，结算另计。',None),
      'vid_0053_012':(603,'01:02:19–01:02:49。不要B我嘛胜 +300。翻前双方投入282，底池603；翻牌下注723，香蕉f弃牌，未跟的723退回。',None),
      'vid_0131_002':(315,'01:32:14–01:33:00。奶茶你泡不胜。四家翻前各69，翻牌四家过牌；转牌奶茶你泡不下注159，屏幕横幅474，其他三家弃牌。没有河牌。',None),
      'vid_0131_003':(255,'01:33:02–01:33:34。GG水上胜 +170。GG水上先加75，之后我的喇叭很大与Ysishve跟；翻牌129下注清楚可见（255→384），两家弃牌，129退回。',None),
      'vid_0131_004':(576,'01:33:36–01:34:38。许晓女王胜 +292。翻前72、再加到264、跟192。三街底池576且筹码不变。赢家亮A♠5♣，奶茶你泡不盖牌。',None),
      'vid_0131_005':(5052,'01:34:40–01:36:38。奶茶你泡不胜主池4128，顺风顺水顺胜边池924。翻牌首注180三家跟，Jsinsi先加到1692，顺风顺水顺剩余1418全下跟至1598，奶茶你泡不剩余956全下跟至1136，另两家弃牌。94退回，实际争夺5052；保险另计。',None),
      'vid_0131_006':(1602,'01:36:40–01:37:40。洲洲赢赢胜 +855。翻牌63、首注33四家跟成228；转牌洲洲赢赢153，仅Jsinsi跟；河牌Jsinsi下注534并获跟。底池1602。',None),
      'vid_0131_007':(132,'01:37:42–01:38:12。GG水上胜 +78。翻前48一跟成132；翻牌66无人跟注，横幅198含退回66。',None),
      'vid_0131_009':(734,'01:39:18–01:40:08。Jsinsi胜 +364。全下349，我的喇叭很大加到718，其他人弃牌；屏幕分列734及未匹配369，公共牌发完后摊牌。鱿鱼1→0，结算另计。',None),
      'vid_0131_010':(741,'01:40:10–01:41:00。GG水上胜 +399。翻前60两家跟；翻牌111一跟成441，转牌150一跟成741，河牌后手不变，双方过牌摊牌。',None),
      'vid_0131_011':(726,'01:41:02–01:42:00。Jsinsi胜 +360。翻牌两家各144，底池144→432；转牌过牌；河牌147、加到1020，Ysishve弃牌。退回873，争夺726，扣18。',None),
      'vid_0211_003':(63,'02:12:35–02:13:19。天气zzz胜 +53，亮9♠T♦。翻前底池63，翻牌下注63无人跟，显示126含未跟额；鱿鱼最后一条结算另计。',None),
      'vid_0211_004':(2790,'02:13:21–02:14:27。我的哪哪很胜 +1455。奶茶开60、占据o跟60，我的哪哪很全下1314，大盲补1308，其余人全弃；摊牌底池2790。',None),
      'vid_0211_006':(1908,'02:15:21–02:16:55。小黑牙膏胜 +1203。翻牌六家过牌；转牌底池318，天气zzz下注159，占据o和新币担保88跟，小黑牙膏加到636，天气zzz弃，占据o补477，新币担保88弃。河牌牌面出现时底池已为1908，双方筹码不再变化；小黑牙膏亮牌、占据o盖牌。',None),
    }
    for h,(pot,note,board) in corrections.items():
        record_proof(db,h,pot,note,board)
        db.execute('UPDATE actions SET is_inferred=0 WHERE hand_id=?',(h,))

    overrides={
      'vid_0053_002':(A,['Bb3 Eb6 Cc6 Dc6 Ar63 Gf Fc63 Bf Ef Cf Df','Ax Fx','At114 Fc114','At198 Ff']),
      'vid_0053_003':(A,['Eb3 Cb6 Df Af Gc6 Fc6 Bc6 Er69 Cf Gc63 Fc63 Bf','Ex Gx Ft240 Ef Gf']),
      'vid_0131_002':(B,['Ib3 Ab6 Bc6 Hc6 Cc6 Df Gc6 Ec6 If Ar69 Bf Hf Cc63 Gc63 Ec63','Ax Cx Gx Ex','At159 Cf Gf Ef']),
      'vid_0131_003':(B,['Ab3 Bb6 Hf Ff Cf Df Gr75 Ec75 If Af Bc69','Bx Gt129 Ef Bf']),
    }
    for hand,(names,streets) in overrides.items():
        route=route_from(streets,names)
        replace_route(db,hand,route)
        if hand=='vid_0131_002':
            db.execute("DELETE FROM hand_players WHERE hand_id=? AND player_id=(SELECT player_id FROM players WHERE display_name='Jsinsi')",(hand,))

    h='vid_0053_010'
    db.execute("DELETE FROM hand_players WHERE hand_id=? AND player_id=(SELECT player_id FROM players WHERE display_name='香蕉f')",(h,))
    db.execute("UPDATE hand_players SET hole_cards='As,5c' WHERE hand_id='vid_0131_004' AND player_id=(SELECT player_id FROM players WHERE display_name='许晓女王')")
    h='vid_0131_005'
    pre=[a for a in current_route(db,h) if a[0]=='preflop']
    replace_route(db,h,pre+route_from(['','Fx Ct180 Gc180 Ec180 Ac180 Fr1692 Cc1418 Gf Ef Ac956'],B))
    h='vid_0211_004'
    pre=current_route(db,h)
    pre=[a for a in pre if not (a[1] in ('小黑牙膏','天气zzz','奶茶你泡不','占据o') and a[2]=='fold')]
    replace_route(db,h,pre+[('preflop',n,'fold',0) for n in ('小黑牙膏','天气zzz','奶茶你泡不','占据o')])
    h='vid_0211_006'
    pre=[a for a in current_route(db,h) if a[0] in ('preflop','flop')]
    replace_route(db,h,pre+route_from(['','','Bx Jt159 Ec159 Ff Kf Dc159 Br636 Jf Ec477 Df','Bx Ex'],C))

    for h,room,board,pot,button,names,streets,cards,net,note in [
      ('vid_0131_012','785736','4h,7s,Jd,3c,Jh',162,'I',B,
       ['Ab3 Bb6 Hf Ff Cc6 Df Gc6 Ec6 If Af Bx','Bx Cx Gx Ex','Bx Cx Gx Et54 Bf Cf Gc54','Gx Ex'],
       {'E':'2s,2c','G':'8h,5s'},{},'01:42:02–01:42:58。我的喇叭很大胜，J和2两对。翻牌54四家过牌；转牌54一跟，河牌162不变。'),
      ('vid_0211_007','795870','Td,6c,6s,7h,Ks',3922,'A',C,
       ['Bb3 Jb6 Gf Er66 Fc66 Lf Kc66 Df Ac66 Bc63 Jr279 Ec213 Ff Kc213 Af Bc213',
        'Bx Jx Ex Kx','Bx Jx Ex Kt855 Bc855 Jf Ec855','Bt540 Ef Kc41'],
       {'B':'8h,6h','K':'Qc,Tc'},{'B':2726},'02:16:57–02:19:38。小黑牙膏胜 +2726。翻前1275；翻牌过牌；转牌三家各855至3840。河牌540，对手筹码仅41并摊牌，退回499，争夺3922。'),
      ('vid_0211_008','795870','Ah,6s,Td,4c,8s',1140,'B',C,
       ['Jb3 Gb6 Er108 Ff Lf Dc108 Af Bf Jc105 Gc102','Jx Gx Ex Dx','Jt228 Gf Ec228 Dc228','Jt570 Ef Df'],
       {},{'J':783},'02:19:40–02:21:02。天气zzz胜 +783。八人前注24，翻牌456四家过牌；转牌三家各228，河牌570无人跟。'),
      ('vid_0211_009','795870','9c,Qc,6c',396,'J',C,
       ['Gb3 Eb6 Fc6 Lc6 Kf Dr72 Af Bc72 Jc72 Gf Ec66 Fc66 Lf','Ex Fx Dt267 Bf Jf Ef Ff'],
       {},{'D':310},'02:21:04–02:22:12。新币担保88胜。翻前底池396，翻牌267无人跟，横幅663含退回。'),
      ('vid_0211_010','795870','6c,7h,Tc,Ts,5d',4893,'G',C,
       ['Eb3 Fb6 Lc6 Kc6 Dc6 Ar66 Bf Jf Gr252 Ec249 Fc246 Lf Kf Dc246 Ac186',
        'Et402 Ff Df Af Gc402','Et228 Gc228','Ea1167 Gc1167'],
       {'E':'4d,3c','G':'Qs,Qd'},{'E':2823},'02:22:14–02:24:14。占据o胜 +2823。翻牌1299，402一跟；转牌228一跟；河牌全下1167一跟，底池4893。4♦3♣以七高顺子胜。'),
    ]:
        add_new(db,h,room,board,pot,names[button],route_from(streets,names),
                {names[k]:v for k,v in cards.items()},{names[k]:v for k,v in net.items()},note)

    db.execute('CREATE TABLE IF NOT EXISTS capture_pending(capture_id TEXT PRIMARY KEY, first_frame TEXT, reason TEXT)')
    pending=[
      ('20261129_005328_open','005328.jpg','从首手翻前结束附近开始，缺较早翻前行动'),
      ('20261129_005328_tail','010323.jpg','末手只拍到翻前行动'),
      ('20261129_013146_open','013146.jpg','首手从翻牌和全下结算开始，缺翻前'),
      ('20261128_021127_open','021127.jpg','首手从后段开始，缺翻前至转牌'),
      ('20261128_021127_tail','022414.jpg','末手拍到翻前加到300，录制结束前未结算'),
    ]
    db.executemany('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)',pending)
    assert not db.execute('PRAGMA foreign_key_check').fetchall()


