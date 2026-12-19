import csv
import re
import sqlite3
from collections import Counter
from pathlib import Path
from import_poker import SCHEMA, export_profiles

STREETS = ('preflop', 'flop', 'turn', 'river')
GAP = re.compile(r'推断|推导|未拍到|没拍到|未录到|无关[键鍵]帧|未打完|进行中|未见金额|金额未见|录制开始前|无法确认|无法按街|中途开始|未捕获|缺帧|仅尾段|遮挡')
RESULT = re.compile(r'胜|收池|收底池|平分|分池|赢得')

def check(hand, roster, actions):
    notes = hand['notes'] or ''
    if not actions:
        return '无行动记录'
    if any(a['is_inferred'] != 0 for a in actions) or GAP.search(notes):
        return '行动有推断或备注标明缺口'
    blinds = [a for a in actions if a['action'] == 'blind']
    if any(a['street'] != 'preflop' for a in blinds):
        return '盲注街次与翻前行动冲突'
    has_result = RESULT.search(notes) or (hand['source'] == 'opponents_md' and any((p['net'] or 0) > 0 for p in roster.values()))
    if not hand['pot'] or not has_result:
        return '底池或结果无法核实'
    if any(a['action'] in ('blind','bet','raise','call','allin') and not a['amount'] for a in actions):
        return '筹码行动金额缺失'
    allins = [a for a in actions if a['action'] == 'allin']
    if len(allins) > 1:
        return '全下性质或边池需逐手核实'
    active = set(roster)
    locked = set()
    pending = set(active)
    bomb = bool(actions) and actions[0]['action'] == 'post'
    if bomb and (len([a for a in actions if a['action']=='post' and a['amount']==20]) != len(roster) or blinds):
        return '炸弹底池强制投入不完整'
    street = 1 if bomb else 0
    wager = False
    for a in actions:
        who, kind = a['player_id'], a['action']
        if kind in ('blind','post'):
            continue
        if a['street'] not in STREETS:
            return '未知街次'
        next_street = STREETS.index(a['street'])
        if next_street != street:
            if next_street != street + 1 or pending or len(active) < 2:
                return '街次跳跃或上一街未闭合'
            street, pending, wager = next_street, active - locked, False
        if who not in pending or len(active) < 2:
            return '行动顺序或玩家名册无法闭合'
        if kind == 'fold':
            active.remove(who)
        elif kind in ('bet', 'raise', 'allin'):
            if street and ((kind == 'bet' and wager) or (kind == 'raise' and not wager)):
                return '下注与加注顺序不一致'
            wager = True
            if kind == 'allin':
                locked.add(who)
            pending = active - locked
        elif kind == 'check' and wager or kind == 'call' and street and not wager:
            return '过牌或跟注缺少对应行动'
        elif kind not in ('check', 'call'):
            return '未知行动'
        pending.discard(who)
    cards = (hand['board'] or '').replace('10', 'T').split(',') if hand['board'] else []
    verified_short_call = (hand['hand_id'] == 'shots_20261130_015628_04' and '超额33退回' in notes) or (hand['hand_id'] == 'shots_20261130_025357_06' and '超额401退回' in notes)
    verified_short_call = verified_short_call or (hand['hand_id']=='shots_20261130_182619_13' and '退回21' in notes)
    verified_short_call = verified_short_call or (hand['hand_id']=='shots_20261130_232046_09' and '超额369退回' in notes)
    verified_side_pot = hand['hand_id'] == 'vid_0131_005' and '实际争夺5052' in notes and len(active) == 3
    runout = not pending and ((len(active) == 2 and (bool(locked) or verified_short_call)) or verified_side_pot)
    if len(cards) != (5 if runout else street + 2 if street else 0) or len(set(cards)) != len(cards) or any(not re.fullmatch(r'[2-9TJQKA][cdhs]', x) for x in cards):
        return '公共牌和结束街次不一致'
    if len(active) == 1 and actions[-1]['action'] == 'fold':
        return ''
    if (street == 3 or runout) and not pending and len(active) >= 2:
        if all(len((roster[p]['hole_cards'] or '').split(',')) == 2 for p in active):
            return ''
        if (hand['source'] == 'assistant_session' and len(active) == 2
                and '赢家亮牌，另一名存活玩家盖牌。' in notes
                and sum(bool(roster[p]['hole_cards']) for p in active) == 1):
            return ''
        if len(active) == 2 and '跟注261后盖牌' in notes and hand['hand_id'] == 'vid_0329_002':
            return ''
        if hand['source'] in ('screenshots_022129','screenshots_025357') and ('盖牌' in notes or '仅展示' in notes) and any(roster[p]['sample_role']=='showdown' for p in active):
            return ''
        if hand['hand_id'] in ('vid_0053_007','vid_0131_004','vid_0211_006') and '盖牌' in notes and len(active) == 2:
            return ''
        if hand['hand_id'] == 'shots_20261130_180638_18' and '两家盖牌' in notes:
            return ''
        if hand['hand_id'] in ('shots_20261130_182619_04','shots_20261130_182619_12') and '盖牌' in notes and any(roster[p]['hole_cards'] for p in active):
            return ''
        if hand['hand_id'] in ('shots_20261130_232046_02','shots_20261130_232046_10') and '盖牌' in notes and any(roster[p]['hole_cards'] and roster[p]['sample_role']=='showdown' for p in active):
            return ''
        return '摊牌结局需逐手核实'
    return '终局动作无法闭合'

def main():
    source = sqlite3.connect('poker.sqlite')
    source.row_factory = sqlite3.Row
    output = Path('poker_complete.sqlite')
    temporary = output.with_suffix('.building.sqlite')
    temporary.unlink(missing_ok=True)
    target = sqlite3.connect(temporary)
    target.execute('PRAGMA foreign_keys=ON')
    target.executescript(SCHEMA)
    counts = Counter()
    with target, Path('hand_review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['手牌ID','来源','结果','首个剔除原因'])
        for h in source.execute('SELECT * FROM hands ORDER BY hand_id'):
            key = (h['hand_id'],)
            roster = {p['player_id']: p for p in source.execute('SELECT * FROM hand_players WHERE hand_id=?', key)}
            actions = source.execute('SELECT * FROM actions WHERE hand_id=? ORDER BY record_order', key).fetchall()
            reason = check(h, roster, actions)
            counts[reason or '保留'] += 1
            writer.writerow([*key,h['source'],'剔除' if reason else '保留',reason])
            if reason:
                continue
            target.execute('INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING', tuple(h))
            for player in roster.values():
                target.execute('INSERT INTO players SELECT ?,? WHERE TRUE ON CONFLICT DO NOTHING',
                               tuple(source.execute('SELECT * FROM players WHERE player_id=?',(player['player_id'],)).fetchone()))
                target.execute('INSERT INTO hand_players VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING', tuple(player))
            target.executemany('INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING', actions)
    target.executescript("""
    CREATE VIEW player_preflop_stats AS
    WITH samples AS (
      SELECT hp.player_id, h.table_blinds, h.squid_game, h.hand_id,
       MAX(CASE WHEN a.action IN ('call','raise','allin') THEN 1 ELSE 0 END) AS vpip,
       MAX(CASE WHEN a.action IN ('raise','allin') THEN 1 ELSE 0 END) AS pfr
      FROM hand_players hp JOIN hands h USING(hand_id)
      JOIN actions a ON a.hand_id=hp.hand_id AND a.player_id=hp.player_id
      WHERE a.street='preflop' AND a.action<>'post'
      GROUP BY 1,2,3,4
    )
    SELECT p.display_name, s.player_id, s.table_blinds, s.squid_game,
      COUNT(*) AS sample_hands, SUM(vpip) AS vpip_hands, SUM(pfr) AS pfr_hands,
      AVG(vpip) AS vpip_rate, AVG(pfr) AS pfr_rate
    FROM samples s JOIN players p USING(player_id) GROUP BY 1,2,3,4;
    """)
    with Path('complete_preflop_stats.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['玩家','玩家ID','盲注','鱿鱼局','样本手数','VPIP手数','PFR手数','VPIP样本比例','PFR样本比例','倾向置信度'])
        for row in target.execute('SELECT * FROM player_preflop_stats ORDER BY sample_hands DESC, display_name'):
            writer.writerow([*row, '极低' if row[4] < 10 else '低'])
    if source.execute("SELECT 1 FROM sqlite_master WHERE name='player_aliases'").fetchone():
        target.executemany('INSERT INTO player_aliases VALUES(?,?)', [
            tuple(row) for row in source.execute('SELECT alias,player_id FROM player_aliases')
            if target.execute('SELECT 1 FROM players WHERE player_id=?',(row['player_id'],)).fetchone()
        ])
        target.commit()
    if source.execute("SELECT 1 FROM sqlite_master WHERE name='capture_pending'").fetchone():
        target.execute('CREATE TABLE capture_pending(capture_id TEXT PRIMARY KEY, first_frame TEXT, reason TEXT)')
        target.executemany('INSERT INTO capture_pending VALUES(?,?,?)',
                           (tuple(row) for row in source.execute('SELECT * FROM capture_pending')))
        target.commit()
    export_profiles(target, Path('complete_player_profiles.csv'))
    assert target.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
    assert not target.execute('PRAGMA foreign_key_check').fetchone()
    print(ascii(counts))
    for t in ('hands','players','hand_players','actions'):
        print(t,target.execute(f'SELECT count(*) FROM {t}').fetchone()[0])
    target.close()
    temporary.replace(output)

if __name__ == '__main__':
    main()














