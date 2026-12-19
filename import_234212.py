import sqlite3

from import_180638 import derived_pot, read_route
from import_232046 import NAMES


SOURCE = 'screenshots_234212'
# Hand number, first captured frame, button, board, contested pot, winner, street actions.
HANDS = [
    (1,'234212','D','2h,6s,7c,7h,7d',873,'L','Kb3 Tb6 Rf Ur57 Af Jf Lc57 Ef Df Kc54 Tf','Kx Ux Lx','Kt69 Ur300 Lc300 Kf','Ux Lx'),
    (2,'234257','K','2h,9c,4d,6d,5c',1302,'K','Tb3 Rb6 Uf Ac6 Jc6 Lf Er72 Df Kc72 Tf Rf Ac66 Jf','Ax Ex Kt129 Ac129 Ef','Ax Kt258 Aa393 Kc135',''),
    (3,'234409','T','',609,'L','Rb3 Ub6 Af Jf Lr57 Ef Df Kc57 Tc57 Rr231 Uf Lr639 Kf Tf Rf','','',''),
    (4,'234451','R','Kh,5h,Kc',135,'U','Ub3 Ab6 Jf Lc6 Ec6 Df Kc6 Tf Rf Uc3 Ax','Ux Ax Lx Et39 Kf Ur174 Af Lf Ef','',''),
    (5,'234606','U','3d,7s,Kh,4s,9s',399,'T','Ab3 Jb6 Lf Ef Dc6 Kc6 Tc6 Rf Uf Ac3 Jx','Ax Jx Dx Kx Tt30 Af Jf Dc30 Kf','Dx Tx','Dt141 Tc141'),
    (6,'234718','A','2d,3c,8h,Ah,6d',2160,'L','Jb3 Lb6 Ec6 Df Kf Tc6 Rr60 Uf Af Jf Lc54 Ec54 Tc54','Lx Ex Tx Rx','Lx Ex Tx Rt270 Lc270 Ef Tc270','Lx Tt540 Rf Lc540'),
    (7,'234921','J','Ah,8d,5d,Td',1182,'J','Lb3 Eb6 Dc6 Kf Tf Rf Uc6 Af Jr60 Lf Ec54 Df Uc54','Ex Ux Jt144 Ef Uc144','Ut339 Jr930 Uf',''),
]
CARDS = {
    1: {'L':'Ah,Kh','U':'Qs,Ad','E':'6d'},
    2: {'K':'Ad,9d','A':'6c,Kc','R':'7h,8s'},
    5: {'T':'Qc,7c','D':'Th,8c'},
    6: {'L':'As,Jc','T':'Ac,5c','K':'3d,2h'},
    7: {'J':'4c,6c'},
}
NET = {1:495, 3:357, 5:208, 6:1269, 7:618}
SHOWDOWN = {1:'LU', 2:'KA', 5:'TD', 6:'LT'}
NOTES = {
    1:'首帧已到大盲行动前，九座、按钮、各行动标签和筹码仍清楚。翻前204等于前注27、三家各57及大盲6。转牌69、加到300、跟300，原下注者弃牌。河牌双方过牌并亮牌。',
    2:'翻牌下注129跟一，转牌下注258后短码全下到393，补135后发完公共牌。画面显示获胜净额525，包含162保险支出。',
    3:'翻前57、再加到231、再加到639，余下三家依次弃牌，最大投入超额408退回。',
    4:'翻牌下注39，小盲加到174，其他人弃牌，最大投入超额135退回。',
    5:'用按钮位置和五人各6进翻牌复核盲位，开局前两帧显示排行榜。翻牌下注30获得一人跟注，转牌过牌，河牌141跟注后摊牌。',
    6:'河牌顺风顺水顺下注540，提里咖啡好弃牌。奶茶你泡不补540后以AJ摊牌获胜，画面净赢1269与最终筹码变化相符。',
    7:'转牌339、加到930，下注者弃牌；退回591，争夺1182。',
}


def main():
    with sqlite3.connect('poker.sqlite') as db:
        db.execute('PRAGMA foreign_keys=ON')
        ids = {
            seat: db.execute('SELECT player_id FROM players WHERE display_name=?', (name,)).fetchone()[0]
            for seat, name in NAMES.items()
        }
        for index, frame, button, board, pot, winner, *streets in HANDS:
            route = list(read_route(streets))
            assert {seat for _, seat, _, _ in route} == set(NAMES)
            assert derived_pot(route, 27) == pot, (index, derived_pot(route, 27), pot)
            known_cards = (board.split(',') if board else []) + [
                card for cards in CARDS.get(index, {}).values() for card in cards.split(',')
            ]
            assert len(known_cards) == len(set(known_cards)), (index, known_cards)
            hand = f'shots_20261130_234212_{index:02}'
            notes = f'首张采用截图{frame}。房间722306，经典鱿鱼局，9人前注共27。{NAMES[winner]}收池。'
            notes += NOTES[index]
            db.execute(
                'INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) '
                'ON CONFLICT DO UPDATE SET pot=excluded.pot,board=excluded.board,notes=excluded.notes',
                (hand, SOURCE, '3/6', 3, 6, '722306', None, board or None, 'verified', None, None, pot, 1, notes),
            )
            db.execute('DELETE FROM actions WHERE hand_id=?', (hand,))
            db.execute('DELETE FROM hand_players WHERE hand_id=?', (hand,))
            positions = {route[0][1]: 'SB', route[1][1]: 'BB', button: 'BTN'}
            db.executemany('INSERT INTO hand_players VALUES(?,?,?,?,?,?)', [
                (hand, ids[seat], CARDS.get(index, {}).get(seat), positions.get(seat),
                 NET.get(index) if seat == winner else None,
                 'showdown' if seat in SHOWDOWN.get(index, '') else 'recorder')
                for seat in NAMES
            ])
            db.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)', [
                (hand, order, ids[seat], street, action, amount, 0, NAMES[seat], action, None)
                for order, (street, seat, action, amount) in enumerate(route, 1)
            ])
        db.execute('INSERT OR REPLACE INTO capture_pending VALUES(?,?,?)',
                   ('20261130_234212_08', '235027.jpg', '录制结束时仍在翻前，缺后续行动和收池。'))


if __name__ == '__main__':
    main()
