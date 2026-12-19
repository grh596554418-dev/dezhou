import sqlite3

from import_180638 import derived_pot, read_route


NAMES = dict(J='咕咕鸡鸡哒', L='奶茶你泡不', E='友钱2', D='混炸69',
             K='Ysishve', T='顺风顺水顺', R='提里咖啡好', U='湖南杀猪粉', A='失去的')
SOURCE = 'screenshots_232046'

# Hand number, first frame time, button, board, contested pot, winners, street actions.
HANDS = [
    (2,'232119','T','5h,Jd,8s,Qd,7h',423,'D','Rb3 Ub6 Ac6 Jf Lc6 Ec6 Dr78 Kf Tf Rc75 Uc72 Af Lc72 Ec72','Rx Ux Lx Ex Dx','Rx Ux Lx Ex Dx','Rx Ux Lx Ex Dx'),
    (3,'232249','R','Ks,Ts,6h,Th,6c',2754,'EU','Ub3 Ab6 Jf Lr57 Ec57 Df Kf Tf Rf Uc54 Af','Ux Lx Et102 Ur444 Lc444 Ea1053 Uc609 Lf','',''),
    (4,'232355','U','Qc,Jh,8s,Ah,3c',951,'T','Ab3 Jb6 Lc6 Ec6 Df Kf Tr33 Rf Uf Af Jc27 Lc27 Ec27','Jx Lx Ex Tt81 Jc81 Lf Ec81','Jx Ex Tt273 Jf Ec273','Ex Tt477 Ef'),
    (5,'232504','A','Jc,6c,Ad,2h,6s',1701,'J','Jb3 Lb6 Ef Dc6 Kf Tr30 Rc30 Uc30 Af Jc27 Lc24 Dc24','Jx Lx Dx Tx Rt72 Uc72 Jc72 Lc72 Df Tc72','Jx Lx Tx Rx Ux','Jx Lx Tx Rx Ut567 Jc567 Lf Tf Rf'),
    (6,'232704','J','Ah,6s,Ks,Kc',213,'L','Lb3 Eb6 Dc6 Kc6 Tf Rf Uc6 Ac6 Jc6 Lc3 Ex','Lt48 Ef Df Kc48 Uf Ac48 Jf','Lt144 Kf Af',''),
    (7,'232804','L','7c,6d,8c,Kd,2d',399,'L','Eb3 Db6 Kf Tc6 Rc6 Uf Af Jf Lc6 Ec3 Dx','Ex Dx Tx Rx Lx','Ex Dx Tx Rt57 Lr171 Ef Df Tf Rc114','Rx Lt480 Rf'),
    (8,'232949','E','Jc,Kd,2s',357,'R','Db3 Kb6 Tf Rr66 Uc66 Af Jf Lc66 Ef Dc63 Kc60','Dx Kx Rt240 Uf Lf Df Kf','',''),
    (9,'233034','D','7h,7d,6d,3c,7c',2934,'D','Kb3 Tb6 Rf Ur108 Af Jf Lf Ec108 Dr468 Kf Tf Ur1764 Ef Dc927','','',''),
    (10,'233152','K','3d,Jh,6s,7s,9c',345,'U','Tb3 Rb6 Uc6 Ac6 Jc6 Lc6 Ef Dc6 Kc6 Tc3 Rx','Tx Rx Ux Ax Jx Lx Dx Kx','Tx Rx Ut90 Ac90 Jf Lf Df Kc90 Tf Rf','Ux Ax Kx'),
    (11,'233310','T','8s,8h,7d,9h,9s',204,'D','Rb3 Ub6 Ac6 Jf Lf Ef Dc6 Kc6 Tc6 Rf Ux','Ux Ax Dt72 Kf Tf Uf Ac72','Ax Dx','Ax Dt246 Af'),
    (12,'233422','R','2d,Kh,7c,2h,Kc',300,'K','Ub3 Ab6 Jc6 Lf Ef Dc6 Kc6 Tf Rr66 Uf Af Jc60 Dc60 Kc60','Jx Dx Kx Rx','Jx Dx Kx Rx','Jx Dx Kt102 Rf Jf Df'),
]
CARDS = {
    2: {'D':'Td,Th','R':'Ac,7c'},
    3: {'E':'Kd,Jd','U':'Js,Kh'},
    4: {'T':'7d,2h','E':'Qs,Td'},
    5: {'J':'3d,6d','U':'3s,3h','L':'As'},
    7: {'L':'6s','R':'Jd,Qd'},
    9: {'D':'Jd,Jh','U':'Tc,Ts','E':'Kc,Qs','K':'Kh,Qd','A':'As,Th'},
    10: {'U':'8c,7d'},
    12: {'K':'8c,6h','R':'6d,Ac','D':'Qs,Tc','J':'6c,9c'},
}
NET = {2:330, 5:1011, 6:150, 7:208, 8:278, 9:1354, 11:117, 12:222}
SHOWDOWN = {2:'RULED',3:'EU',5:'JU',9:'DU',10:'UAK'}
NOTES = {
    2:'五家各78进翻牌，另有一名先平跟6后弃牌。翻牌至河牌均过牌，其余玩家盖牌或展示部分底牌。',
    3:'翻牌102、加到444、全下至1053。湖南杀猪粉补609，奶茶你泡不已跟444后弃牌。双方用KKTTJ平分。',
    6:'转牌144无人跟，下注退回，结算底池213。',
    7:'转牌57、加到171、补114。河牌480无人跟，结算底池399。',
    8:'五家各66进翻牌，两家盲位过牌后下注240，四家弃牌。',
    9:'翻前加到468后再加到1764，混炸69余927全下跟注至1395，超额369退回。摊牌底池2934。',
    10:'转牌90获两家跟注至345。河牌下注栏及筹码保持不变，三家过牌；两家盖牌，湖南杀猪粉亮牌收池。',
    11:'转牌结束底池204。河牌下注246无人跟，结算底池204。',
    12:'翻牌和转牌四家过牌。河牌102无人跟，结算底池300。净赢使用画面记录的222，鱿鱼奖励36另行显示。',
}


def main():
    with sqlite3.connect('poker.sqlite') as db:
        db.execute('PRAGMA foreign_keys=ON')
        ids = {}
        for seat, name in NAMES.items():
            db.execute('INSERT OR IGNORE INTO players(display_name) VALUES (?)', (name,))
            ids[seat], = db.execute('SELECT player_id FROM players WHERE display_name=?', (name,)).fetchone()
        for index, frame, button, board, pot, winners, *streets in HANDS:
            route = list(read_route(streets))
            assert len({seat for _, seat, _, _ in route}) == len(NAMES)
            assert derived_pot(route, 27) == pot, (index, derived_pot(route, 27), pot)
            known_cards = board.split(',') + [card for cards in CARDS.get(index, {}).values() for card in cards.split(',')]
            assert len(known_cards) == len(set(known_cards)), (index, known_cards)
            hand = f'shots_20261130_232046_{index:02}'
            result = '、'.join(NAMES[seat] for seat in winners) + ('平分。' if len(winners) > 1 else '收池。')
            notes = f'首帧约{frame}。房间722306，经典鱿鱼局，9人前注共27。' + result
            notes += NOTES.get(index, '逐街核对行动、筹码和底池。')
            db.execute(
                'INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) '
                'ON CONFLICT DO UPDATE SET pot=excluded.pot,board=excluded.board,notes=excluded.notes',
                (hand, SOURCE, '3/6', 3, 6, '722306', None, board, 'verified', None, None, pot, 1, notes),
            )
            db.execute('DELETE FROM actions WHERE hand_id=?', (hand,))
            db.execute('DELETE FROM hand_players WHERE hand_id=?', (hand,))
            for seat in NAMES:
                position = {route[0][1]:'SB', route[1][1]:'BB', button:'BTN'}.get(seat)
                role = 'showdown' if seat in SHOWDOWN.get(index, '') else 'recorder'
                db.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?)',
                           (hand, ids[seat], CARDS.get(index, {}).get(seat), position,
                            NET.get(index) if seat in winners else None, role))
            db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)',
                           [(hand, order, ids[seat], street, action, amount, 0, NAMES[seat], action, None)
                            for order, (street, seat, action, amount) in enumerate(route, 1)])
        db.executemany('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)', [
            ('20261130_232046_01','232046.jpg','第一帧已经到翻牌全下，缺完整翻前和翻牌行动。'),
            ('20261130_232046_13','233543.jpg','录像在翻前结束，缺后续行动和收池。'),
        ])


if __name__ == '__main__':
    main()
