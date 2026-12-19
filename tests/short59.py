"""Fixed 20 BB fixtures. No selection by strategy, payoff or error."""
from .spots55 import _build


def short_cases():
    streets = ('preflop', 'flop', 'turn', 'river')
    order = (4, 5, 6, 7, 8, 9, 1, 2, 3)
    for n in range(3, 10):
        live = order[9-n:]
        checks = [(s, 0) for s in (*range(2, 10), 1) if s in live]
        for i, street in enumerate(streets):
            label = f'short59_{n}_{street}'
            lines = {'preflop': [(s, None) for s in order[:9-n]]}
            if i:
                # Limp through SB, then BB checks its existing six.
                lines['preflop'].extend((s, 6) for s in live)
                lines.update((previous, checks) for previous in streets[1:i])
            record = _build(label, 9, 2 if i else live[0], street, lines,
                            starts=dict.fromkeys(order, 120))
            snap = record['input_snapshot']
            remaining = 1 + ((n-3)*4+i) % 8
            snap['replay']['game'] = 'classic-squid'
            snap['state'].update(squid_remaining=remaining,
                                 squid_owners=['absent']*(remaining+1) + ['present']*(8-remaining))
            yield label, record
