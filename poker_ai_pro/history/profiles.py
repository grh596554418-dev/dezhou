"""Read auditable profile samples from reviewed, de-duplicated hands (including schema 2)."""
from collections import Counter, defaultdict
from itertools import groupby
from functools import lru_cache
import json
from pathlib import Path

@lru_cache(maxsize=1)
def reviewed_holds():
    records = json.loads(Path(__file__).with_name("profile_review_holds.json").read_text(encoding="utf-8"))
    return {(r["platform"], r["external_key"], r["content_hash"]) for r in records}


def held_hand_ids(db):
    # A canonical copy of a confirmed duplicate represents the same reviewed hand.
    holds = sorted(reviewed_holds())
    if not holds:
        return set()
    slots = ','.join('(?,?,?)' for _ in holds)
    query = f"""WITH RECURSIVE evidence(platform, external_key, hash) AS (VALUES {slots}),
        held(id) AS (
            SELECT h.id FROM hands h JOIN sources s ON s.id=h.source_id
            JOIN evidence e ON (s.platform,h.external_key,h.content_hash)=(e.platform,e.external_key,e.hash)
            UNION
            SELECT CASE WHEN d.first_hand=held.id THEN d.second_hand ELSE d.first_hand END
            FROM held JOIN duplicate_reviews d ON held.id IN (d.first_hand,d.second_hand)
            WHERE d.status='confirmed'
        ) SELECT id FROM held"""
    return {r[0] for r in db.execute(query, [value for hold in holds for value in hold])}


def responses(actions):
    """First decision against exactly one raise, separated by prior investment."""
    limpers = set()
    blinds = []
    raises = 0
    for index, (seat, kind) in enumerate(actions):
        if kind == 'blind':
            blinds.append(seat)
        if raises == 1 and kind in ('fold', 'call', 'raise'):
            role = ('limper' if seat in limpers else
                    'big_blind' if blinds and seat == blinds[-1] else None)
            if role:
                yield index, seat, role, kind
        if kind == 'raise':
            raises += 1
            if raises == 2:
                break
        if kind == 'call' and not raises:
            limpers.add(seat)


def samples(db, *, player=None, game=None, exclude_sha=None, platform=None, before_utc=None):
    # Read old projections without promoting hands whose projection was withheld.
    # A missing decision is valid only for the BB winning an unopened walk.
    conditions = ['EXISTS (SELECT 1 FROM preflop_opportunities o WHERE o.hand_id=h.id)']
    params = []
    if platform is not None:
        conditions.append('s.platform=?')
        params.append(platform)
    if player is not None:
        conditions.append('EXISTS (SELECT 1 FROM roster r WHERE r.hand_id=h.id AND r.player_id=?)')
        params.append(player)
    if game is not None:
        conditions.append('(h.sb,h.bb,h.mode)=(?,?,?)')
        params.extend(game)
    if exclude_sha:
        conditions.append("""s.sha256<>? AND NOT EXISTS (
            SELECT 1 FROM duplicate_reviews d JOIN hands other
              ON other.id=CASE WHEN d.first_hand=h.id THEN d.second_hand ELSE d.first_hand END
            JOIN sources os ON os.id=other.source_id
            WHERE h.id IN (d.first_hand,d.second_hand) AND d.status<>'distinct' AND os.sha256=?)""")
        params.extend((exclude_sha, exclude_sha))
    if before_utc:
        conditions.append("""json_valid(h.raw_json)
            AND (json_extract(h.raw_json,'$.ended_utc') LIKE '%Z'
                 OR json_extract(h.raw_json,'$.ended_utc') LIKE '%+00:00')
            AND julianday(json_extract(h.raw_json,'$.ended_utc')) < julianday(?)""")
        params.append(before_utc)
    held = held_hand_ids(db)
    selection = """SELECT h.id,h.sb,h.bb,h.mode,s.id source_id,s.platform FROM profile_hands h
                   JOIN sources s ON s.id=h.source_id WHERE """ + ' AND '.join(conditions)
    events = defaultdict(list)
    for hand, ordinal, kind in db.execute(f"""WITH selected AS ({selection})
        SELECT e.hand_id,e.roster_ordinal,e.kind FROM selected JOIN events e ON e.hand_id=selected.id
        WHERE e.street='preflop' AND e.kind<>'refund' ORDER BY e.hand_id,e.seq""", params):
        events[hand].append((ordinal, kind))
    roster = db.execute(f"""WITH selected AS ({selection})
        SELECT h.*,r.ordinal,r.player_id,p.canonical_name,o.vpip,o.pfr
        FROM selected h JOIN roster r ON r.hand_id=h.id
        LEFT JOIN preflop_opportunities o ON o.hand_id=h.id AND o.roster_ordinal=r.ordinal
        LEFT JOIN players p ON p.id=r.player_id WHERE r.dealt IS NOT 0 ORDER BY h.id,r.ordinal""", params)
    for hand, members in groupby(roster, key=lambda r:r['id']):
        members = list(members)
        if hand in held:
            continue
        line = events[hand]
        if len(line) < 2 or any(r['vpip'] is None and r['ordinal'] != line[1][0] for r in members):
            continue
        decisions = {seat:(role,kind) for _,seat,role,kind in responses(line)}
        for row in members:
            if row['vpip'] is None or row['player_id'] is None or player is not None and row['player_id'] != player:
                continue
            yield dict(row, response=decisions.get(row['ordinal']))


def metric(hits, total):
    return dict(hits=hits, opportunities=total, rate=hits/total if total else None)


def summarize(rows):
    result = {key:metric(sum(r[key] for r in rows),len(rows)) for key in ('vpip','pfr')}
    for role in ('limper','big_blind'):
        decisions = [r for r in rows if r['response'] and r['response'][0] == role]
        result[role] = metric(sum(r['response'][1]=='fold' for r in decisions),len(decisions))
    return result


def grouped_profiles(db, platform, player=None):
    groups = defaultdict(list)
    for row in samples(db, platform=platform,player=player):
        groups[row['canonical_name'],row['sb'],row['bb'],row['mode']].append(row)
    for (name,sb,bb,mode),rows in sorted(groups.items()):
        stats = summarize(rows)
        profile = dict(player_id=rows[0]['player_id'],platform=platform,canonical_name=name,sb=sb,bb=bb,mode=mode,
                       first_raise_fold={role:stats[role] for role in ('limper','big_blind')})
        for key in ('vpip','pfr'):
            profile.update({key+'_numerator':stats[key]['hits'],key+'_opportunities':len(rows),
                            key+'_rate':stats[key]['rate']})
        if player is not None:
            counts = Counter(r['source_id'] for r in rows)
            profile['sources'] = [dict(s,opportunities=counts[s['id']]) for s in db.execute(
                'SELECT id,locator,sha256 FROM sources ORDER BY id') if s['id'] in counts]
        yield profile
