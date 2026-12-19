import sqlite3
from pathlib import Path

source = sqlite3.connect('poker_complete.sqlite')
output = Path('poker_rebuilt.sqlite')
building = output.with_suffix('.building.sqlite')
with sqlite3.connect(building) as db:
    source.backup(db)
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript("""
    CREATE TABLE stake_rules(
      small_blind INTEGER NOT NULL,
      big_blind INTEGER PRIMARY KEY,
      ante_bb REAL NOT NULL CHECK (ante_bb=0.5),
      rake_rate REAL NOT NULL CHECK (rake_rate=0.03),
      rake_cap_bb INTEGER NOT NULL CHECK (rake_cap_bb=3)
    );
    INSERT INTO stake_rules VALUES (2,4,0.5,0.03,3), (3,6,0.5,0.03,3);
    CREATE TABLE game_modes(
      squid_game INTEGER PRIMARY KEY CHECK (squid_game IN (0,1)),
      mode_code TEXT NOT NULL UNIQUE
    );
    INSERT INTO game_modes VALUES (0,'standard'), (1,'classic_squid');
    CREATE TABLE room_ante_observations(
      room TEXT PRIMARY KEY,
      ante_per_player INTEGER NOT NULL,
      evidence TEXT NOT NULL
    );
    CREATE VIEW hand_rules AS
    SELECT h.hand_id, h.room, h.table_blinds, h.squid_game, m.mode_code,
           s.ante_bb, s.ante_bb*s.big_blind AS standard_ante_per_player,
           o.ante_per_player AS historical_room_ante_per_player,
           EXISTS(SELECT 1 FROM actions a WHERE a.hand_id=h.hand_id AND a.action='post') AS is_bomb_pot,
           CASE WHEN EXISTS(SELECT 1 FROM actions a WHERE a.hand_id=h.hand_id AND a.action='post') THEN 0
                ELSE COALESCE(o.ante_per_player,s.ante_bb*s.big_blind) END AS ante_per_player,
           s.rake_rate, s.rake_cap_bb, s.rake_cap_bb*s.big_blind AS rake_cap_chips,
           h.pot AS recorded_pot,
           ROUND(MIN(h.pot*s.rake_rate,s.rake_cap_bb*s.big_blind), 2) AS theoretical_rake_before_rounding
      FROM hands h JOIN stake_rules s
        ON s.small_blind=h.small_blind AND s.big_blind=h.big_blind
      JOIN game_modes m ON m.squid_game=h.squid_game
      LEFT JOIN room_ante_observations o USING(room);
    """)
    db.execute('INSERT INTO room_ante_observations VALUES (?,?,?)',
               ('426041',4,'Historical observation in handover document; current standard is 0.5 BB'))
    if db.execute("SELECT 1 FROM hands WHERE source='screenshots_180638'").fetchone():
        db.execute('INSERT INTO room_ante_observations VALUES (?,?,?)',
                   ('993050',4,'2/4(4) in capture 20261130_180638; normal hands only'))
    assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
    assert db.execute('PRAGMA foreign_key_check').fetchall() == []
    assert db.execute('SELECT COUNT(*) FROM hand_rules').fetchone() == db.execute('SELECT COUNT(*) FROM hands').fetchone()
    print(db.execute('SELECT table_blinds,mode_code,standard_ante_per_player,rake_cap_chips,COUNT(*) FROM hand_rules GROUP BY 1,2').fetchall())
    print(db.execute('SELECT COUNT(*) FROM hand_rules WHERE historical_room_ante_per_player IS NOT NULL').fetchone())
    assert all(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone() == source.execute(f'SELECT COUNT(*) FROM {table}').fetchone() for table in ('hands','players','hand_players','actions'))
db.close()
source.close()
building.replace(output)


