import argparse
import csv
import io
import sqlite3
import zipfile
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS hands(
 hand_id TEXT PRIMARY KEY, source TEXT, table_blinds TEXT, small_blind INTEGER,
 big_blind INTEGER, room TEXT, start_time TEXT, board TEXT, board_reliability TEXT,
 hero_cards TEXT, hero_name TEXT, pot INTEGER, squid_game INTEGER, notes TEXT);
CREATE TABLE IF NOT EXISTS players(
 player_id INTEGER PRIMARY KEY, display_name TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS hand_players(
 hand_id TEXT REFERENCES hands NOT NULL, player_id INTEGER REFERENCES players NOT NULL,
 hole_cards TEXT, position TEXT, net INTEGER, sample_role TEXT,
 PRIMARY KEY(hand_id, player_id));
CREATE TABLE IF NOT EXISTS actions(
 hand_id TEXT, record_order INTEGER, player_id INTEGER, street TEXT, action TEXT,
 amount INTEGER, is_inferred INTEGER, raw_name TEXT, original_action TEXT,
 source_action_id INTEGER, PRIMARY KEY(hand_id, record_order),
 FOREIGN KEY(hand_id, player_id) REFERENCES hand_players(hand_id, player_id));
CREATE TABLE IF NOT EXISTS player_aliases(alias TEXT PRIMARY KEY, player_id INTEGER NOT NULL REFERENCES players);
CREATE INDEX IF NOT EXISTS hand_players_by_player ON hand_players(player_id, hand_id);
CREATE INDEX IF NOT EXISTS actions_by_player ON actions(player_id, hand_id);
CREATE VIEW IF NOT EXISTS player_coverage AS
 SELECT p.player_id, p.display_name, COUNT(*) AS hand_rows,
 COUNT(DISTINCT h.source) AS sources, MIN(h.start_time) AS first_known_time,
 MAX(h.start_time) AS last_known_time,
 SUM(CASE WHEN hp.sample_role='showdown' THEN 1 ELSE 0 END) AS showdown_role_rows
 FROM players p JOIN hand_players hp USING(player_id) JOIN hands h USING(hand_id)
 GROUP BY p.player_id;
CREATE VIEW IF NOT EXISTS player_action_evidence AS
 SELECT player_id, h.source, h.table_blinds, h.squid_game, street, action, is_inferred,
 COUNT(*) AS action_rows, COUNT(DISTINCT hand_id) AS hand_rows
 FROM actions JOIN hands h USING(hand_id) GROUP BY 1,2,3,4,5,6,7;
"""

def read_source(path):
    source = sqlite3.connect(':memory:')
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            files = [item for item in archive.infolist() if not item.is_dir()]
            if len(files) != 1:
                raise ValueError('Expected one SQLite database in the ZIP')
            data = archive.read(files[0])
    else:
        data = path.read_bytes()
    if not data.startswith(b'SQLite format 3\0'):
        raise ValueError('Expected SQLite file header')
    source.deserialize(data)
    if source.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise ValueError('Source integrity check failed')
    return source

def import_hands(source, target):
    source.row_factory = sqlite3.Row
    people_by_hand = {}
    actions_by_hand = {}
    for row in source.execute('SELECT * FROM hand_players ORDER BY player_name'):
        people_by_hand.setdefault(row['hand_id'], []).append(row)
    for row in source.execute('SELECT * FROM actions ORDER BY action_id'):
        actions_by_hand.setdefault(row['hand_id'], []).append(row)
    inserted = 0
    with target:
        target.execute('BEGIN IMMEDIATE')
        for hand in source.execute('SELECT * FROM hands ORDER BY hand_id'):
            hand_id = hand['hand_id']
            blinds = (hand['table_blinds'] or '').split('/')
            small, big = map(int, blinds) if len(blinds) == 2 and all(x.isdecimal() for x in blinds) else (None, None)
            board = hand['board'] or None
            values = (*tuple(hand)[:3], small, big, *tuple(hand)[3:5], board, *tuple(hand)[6:])
            people = []
            ids = {}
            for row in people_by_hand.pop(hand_id, []):
                name = row['player_name']
                if not name or not name.strip():
                    raise ValueError(f'Blank player name in {hand_id}')
                alias = target.execute('SELECT player_id FROM player_aliases WHERE alias=?', (name,)).fetchone()
                if alias:
                    player_id, = alias
                else:
                    target.execute('INSERT INTO players(display_name) VALUES(?) ON CONFLICT DO NOTHING', (name,))
                    player_id, = target.execute('SELECT player_id FROM players WHERE display_name=?', (name,)).fetchone()
                ids[name] = player_id
                people.append((hand_id, player_id, *tuple(row)[2:]))
            actions = []
            for order, row in enumerate(actions_by_hand.pop(hand_id, []), 1):
                action = row['action'].strip().lower()
                actions.append((hand_id, order, ids[row['player_name']], row['street'].strip().lower(),
                                'allin' if action == 'all-in' else action, row['amount'],
                                row['is_inferred'], row['raw_name'], row['action'], row['action_id']))
            prior = target.execute('SELECT * FROM hands WHERE hand_id=?', (hand_id,)).fetchone()
            if prior is not None:
                same_people = target.execute('SELECT * FROM hand_players WHERE hand_id=?', (hand_id,)).fetchall()
                same_actions = target.execute('SELECT * FROM actions WHERE hand_id=? ORDER BY record_order', (hand_id,)).fetchall()
                if prior != values or sorted(same_people) != sorted(people) or [a[:-1] for a in same_actions] != [a[:-1] for a in actions]:
                    raise ValueError(f'Conflicting hand ID: {hand_id}')
                continue
            target.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)', values)
            target.executemany('INSERT INTO hand_players VALUES(?,?,?,?,?,?)', people)
            target.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)', actions)
            inserted += 1
        if people_by_hand or actions_by_hand:
            raise ValueError('Source contains rows without a matching hand')
    return inserted

def export_profiles(target, path):
    query = """
    SELECT c.*,
      COUNT(DISTINCT CASE WHEN a.is_inferred=0 AND a.action NOT IN ('blind','post') THEN a.hand_id END),
      COUNT(CASE WHEN a.is_inferred=0 AND a.action NOT IN ('blind','post') THEN 1 END),
      COUNT(CASE WHEN a.is_inferred=1 THEN 1 END),
      COUNT(DISTINCT CASE WHEN a.is_inferred=0 AND a.street='preflop'
         AND a.action IN ('bet','call','raise','allin') AND a.amount>0 THEN a.hand_id END),
      COUNT(DISTINCT CASE WHEN a.is_inferred=0 AND a.street='preflop'
         AND a.action='raise' THEN a.hand_id END),
      COUNT(DISTINCT CASE WHEN a.is_inferred=0 AND a.action='fold' THEN a.hand_id END),
      COUNT(DISTINCT CASE WHEN a.is_inferred=0 AND a.street IN ('flop','turn','river')
         AND a.action IN ('bet','raise') THEN a.hand_id END)
    FROM player_coverage c LEFT JOIN actions a USING(player_id)
    GROUP BY c.player_id ORDER BY 8 DESC, c.display_name
    """
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['玩家ID','玩家','名册手数','来源数','最早已知时间','最晚已知时间','摊牌角色记录手数',
                         '明确非盲注行动手数','明确非盲注行动条数','推断行动条数','明确翻前付筹码手数',
                         '明确翻前加注手数','明确弃牌手数','明确翻后下注或加注手数','证据覆盖','倾向置信度','画像'])
        for row in target.execute(query):
            visible = row[7]
            coverage = '无明确行动' if visible == 0 else '极少（1–9手）' if visible < 10 else '有限（10–29手）' if visible < 30 else '较多（30手以上）'
            profile = '缺少明确的非盲注行动' if not visible else (
                f'记录中翻前付筹码 {row[10]} 手，其中明确加注单独计为 {row[11]} 手；'
                f'任意街明确弃牌 {row[12]} 手，翻后明确下注或加注 {row[13]} 手。')
            writer.writerow([*row, coverage, '无法可靠估计稳定倾向', profile])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('database', type=Path)
    parser.add_argument('--profiles', type=Path)
    args = parser.parse_args()
    source = read_source(args.source)
    with sqlite3.connect(args.database) as target:
        target.execute('PRAGMA foreign_keys=ON')
        target.executescript(SCHEMA)
        print(f'New hands: {import_hands(source, target)}')
        if target.execute('PRAGMA integrity_check').fetchall() != [('ok',)] or target.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('Output integrity check failed')
        if args.profiles:
            export_profiles(target, args.profiles)

if __name__ == '__main__':
    main()


