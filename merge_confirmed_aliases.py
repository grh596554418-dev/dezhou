import sqlite3

aliases = {'混沌69':'混炸69', '顺风顺水':'顺风顺水顺', '水哥':'肥了个大马',
           '缇里咖啡金':'提里咖啡好'}
with sqlite3.connect('poker.sqlite') as db:
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('BEGIN IMMEDIATE')
    db.execute('PRAGMA defer_foreign_keys=ON')
    db.execute('CREATE TABLE IF NOT EXISTS player_aliases(alias TEXT PRIMARY KEY, player_id INTEGER NOT NULL REFERENCES players)')
    for alias, canonical in aliases.items():
        old = db.execute('SELECT player_id FROM players WHERE display_name=?',(alias,)).fetchone()
        new, = db.execute('SELECT player_id FROM players WHERE display_name=?',(canonical,)).fetchone()
        if old:
            old_id, = old
            assert not db.execute('SELECT 1 FROM hand_players a JOIN hand_players b USING(hand_id) WHERE a.player_id=? AND b.player_id=?',(old_id,new)).fetchone()
            db.execute('UPDATE hand_players SET player_id=? WHERE player_id=?',(new,old_id))
            db.execute('UPDATE actions SET player_id=? WHERE player_id=?',(new,old_id))
            db.execute('UPDATE player_aliases SET player_id=? WHERE player_id=?',(new,old_id))
            db.execute('UPDATE hands SET hero_name=? WHERE hero_name=?',(canonical,alias))
            db.execute('DELETE FROM players WHERE player_id=?',(old_id,))
        db.execute('INSERT INTO player_aliases VALUES(?,?) ON CONFLICT(alias) DO UPDATE SET player_id=excluded.player_id',(alias,new))
    assert not db.execute('PRAGMA foreign_key_check').fetchall()

