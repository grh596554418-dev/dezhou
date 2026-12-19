"""Evidence checks for a single flat action during the initial preflop orbit."""
from dataclasses import replace
from .seat_rules import after, blind_seats


def _read(obs, key):
    field = obs.fields.get(key)
    return field.value if field and .78 <= field.confidence <= 1 else None


def _excluded(obs):
    return any(obs.fields.get(key) and obs.fields[key].value for key in (
        "hand.side_pot", "hand.external_transfers", "identity.room_change",
        "hand.squid_settlement_animation", "hand.settlement_banner"))


def _complete(state):
    return (type(state.pot) is int and state.pot >= 0
            and all(isinstance(a,(list,tuple)) and len(a)==9
                    for a in (state.seats,state.stacks,state.contributions))
            and all(type(b) is int and b>=0 for b in state.contributions))


def inherit_stack(previous, current, obs):
    """A matching secondary read can confirm a previous direct stack, never originate it."""
    key = "seat.1.stack"
    if (previous.status != "ok" or current.status != "ok" or not previous.hand_id
            or not _complete(previous) or not _complete(current)
            or previous.hand_id != current.hand_id or previous.table_id != current.table_id
            or previous.dealer != current.dealer or previous.street != current.street
            or previous.visible_cards != current.visible_cards or current.evidence != obs.frame_id
            or current.seats[0] is False or previous.seats[0] is False
            or 1 in current.folded217 or 1 in current.all_in220 or _excluded(obs)
            or previous.hero_cards and previous.hero_cards != current.hero_cards
            or current.stacks[0] is not None or key not in obs.fields
            or obs.fields[key].value is not None or obs.fields[key].reason != "stack_plate_unconfirmed"
            or current.contributions[0] != previous.contributions[0]
            or _read(obs,"seat.1.bet") != current.contributions[0]
            or current.pot < previous.pot or not previous.evidence):
        return current
    amount = previous.stacks[0]
    if (type(amount) is not int or amount <= 0 or _read(obs,key+"_supplement") != amount
            or _read(obs,key+"_candidate") not in (None,amount)):
        return current
    source = dict(previous.sources219).get(key,previous.evidence)
    seats = current.seats
    occupied = obs.fields.get("seat.1.occupied")
    if (seats[0] is None and occupied and occupied.value is None and occupied.reason=="seat_unconfirmed"
            and _read(obs,"seat.1.not_dealt") is not True and current.hero_to_act is True
            and current.hero_cards and current.hero_cards==(_read(obs,"hero.1"),_read(obs,"hero.2"))
            and _read(obs,"hero.to_act") is True and _read(obs,"hero.card_backs") is False):
        seats = (True,*seats[1:])
    return replace(current, stacks=(amount,*current.stacks[1:]), seats=seats,
                   sources219=(*current.sources219,(key,source)))


def opening_gap242(samples, unit, prior_epochs=(), epochs=()):
    """Only accept one extra, labelled prefix action, with all nine balances checked."""
    from .live_g54 import opening_prefix
    if (not 3 <= len(samples) <= 10 or not prior_epochs or not epochs
            or tuple(prior_epochs)!=tuple(epochs) or len(epochs)<9):
        return False
    _, first, old = samples[0]
    _, last, new = samples[-1]
    if (not old.hand_id or old.hand_id != new.hand_id or old.table_id != new.table_id
            or old.dealer != new.dealer or old.dealer not in range(1,10)
            or first.calibration_id != last.calibration_id):
        return False
    for _, obs, _ in samples:
        if (obs.source_id != first.source_id or _excluded(obs)
                or _read(obs,"dealer") not in (None,old.dealer)
                or _read(obs,"surface") not in (None,"table")):
            return False
    if any(o.status not in ("layout_mismatch","table_layout_unconfirmed")
           or any(_read(o,k) is not None for k in ("pot.total","hand.action_labels","board.1","hero.1"))
           or _read(o,"hero.to_act") is True
           for _,o,_ in samples[1:-1]):
        return False
    order = after(old.dealer)
    sb, bb = blind_seats(old.dealer,order)
    prefixes, balances = [], []
    for index, obs, state in (samples[0],samples[-1]):
        labels = _read(obs,"hand.action_labels")
        if (state.status != "ok" or state.street != "preflop" or state.evidence != obs.frame_id
                or not isinstance(labels,(tuple,list)) or len(labels)!=9 or not _complete(state)
                or not state.seats or not all(x is True for x in state.seats[1:])
                or state.seats[0] is False or _read(obs,"hero.card_backs") is not True
                or _read(obs,"dealer") != state.dealer or _read(obs,"pot.total") != state.pot):
            return False
        totals = []
        for seat,(bet,stack) in enumerate(zip(state.contributions,state.stacks),1):
            if seat==1 and stack is None:
                stack = _read(obs,"seat.1.stack_supplement")
            elif _read(obs,f"seat.{seat}.stack") != stack:
                return False
            if type(stack) is not int or stack<=0 or _read(obs,f"seat.{seat}.bet") != bet:
                return False
            totals.append(bet+stack)
        balances.append(totals)
        row = dict(frame=index,street=state.street,action_labels=labels,contributions=state.contributions,
                   collected=_read(obs,"pot.collected"),pot=state.pot)
        actions = opening_prefix(row,order,sb,bb,unit)
        if actions is None:
            return False
        prefixes.append([(a.seat,a.kind,a.amount) for a in actions])
    before, now = prefixes
    return (balances[0]==balances[1] and len(now)==len(before)+1 and now[:-1]==before
            and now[-1][0]!=1 and (old.stacks[0] is not None or new.stacks[0] is not None))
