"""Synthetic 3/6/3 snapshot builder. Chip accounting independent of foundation."""
from hashlib import sha256
from poker_ai_pro.seat_rules import positions_by_seat


def spot(name, n, hero, moves=(), depth=100, overrides=None):
    """Moves are (seat, target) excluding ante, None means fold. Starts include ante."""
    ring = list(range(1, n+1))
    sb, bb = (1, 2) if n == 2 else (2, 3)
    start = dict.fromkeys(ring, 6*depth)
    start.update(overrides or {})
    paid = [0]*9
    paid[sb-1], paid[bb-1] = 3, 6
    actions, route = [], []
    for i, (seat, target) in enumerate(moves, 1):
        a = dict(seat=seat, street='preflop')
        if target is None:
            kind = 'fold'
        else:
            kind = 'raise' if target > max(paid) else 'call'
            a['amount'] = target-paid[seat-1]
            paid[seat-1] = target
        route.append(dict(a, kind=kind, evidence=f'{i}:{i}:synthetic', pot=3*n+sum(paid)))
        actions.append(dict(a, kind='fold') if kind=='fold' else
                       dict(a, kind='wager', semantics='incremental'))
    ids = [f'{name}-{i}' for i in range(len(actions))]
    common = dict(hand_id=name, table_id='synthetic')
    state = dict(common, revision=1, status='ready', dealer=1, street='preflop',
                 hero_to_act=True, actor=hero, hero_cards=['As','Kh'], visible_cards=[],
                 pot=3*n+sum(paid), contributions=paid, seats=[s <= n for s in range(1,10)],
                 stacks=[start[s]-3-paid[s-1] for s in ring]+[None]*(9-n))
    profile = dict(status='VERIFIED', source='synthetic', variant='NLHE_3_6_3_CUMULATIVE',
                   short_open_rule='FULL_INCREMENT', fold_without_wager=False,
                   clockwise_dealt_seats=ring)
    replay = dict(common, state_version=1, data_class='DEMO', rules_status='VERIFIED',
                  game='standard', game_type='NLHE', blinds=[3,6], ante=3, hero_seat=hero,
                  source_sha256=sha256(name.encode()).hexdigest(), frame=len(actions)+1,
                  timestamp='2026-01-01T00:00:00+00:00', small_blind=sb, big_blind=bb,
                  position=positions_by_seat(1, ring, ring=ring, heads_up_button='SB')[hero],
                  panel_route=route, actions=actions, event_ids=ids, legal_rule_profile=profile,
                  stacks={str(s):start[s] for s in ring})
    return dict(input_snapshot=dict(state=state, replay=replay))


def spots():
    for n, depth in enumerate((20,40,60,100,150,200,300,400), 2):
        name = f'unopened_{n}'
        yield name, spot(name, n, 1 if n<4 else 4, depth=depth)
    prefix = []
    for seat, position in zip((4,5,6,7,8,9,1,2,3),
                              ('UTG','UTG+1','UTG+2','LJ','HJ','CO','BTN','SB','BB')):
        name = 'position_'+position
        yield name, spot(name, 9, seat, prefix)
        prefix.append((seat, 6 if seat==2 else None))
    for name, n, hero, moves, starts in (
        ('limps', 6, 1, [(4,6),(5,6),(6,6)], {}),
        ('open', 4, 1, [(4,24)], {}),
        ('reraise', 5, 1, [(4,18),(5,60)], {}),
        ('heads_up_jam', 2, 2, [(1,117)], {1:120}),
        ('short_call', 2, 2, [(1,117)], {1:120, 2:60}),
        ('multi_allin_closed', 4, 4, [(4,20),(1,26),(2,33),(3,33)], {1:29,2:36}),
        ('multi_allin_reopened', 4, 4, [(4,20),(1,26),(2,34),(3,34)], {1:29,2:37}),
        ('mixed_depths', 5, 1, [(4,60),(5,60)], {2:120,3:2400,4:360,5:900})):
        yield name, spot(name, n, hero, moves, overrides=starts)
