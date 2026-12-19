"""Additional desktop vetoes. Missing evidence never supplies a chip amount."""


def valid(x):
    return type(x) is int and x>=0


def closing_wager228(prior, obs, hand, street, bets, stacks, seats, pot, base, frozen):
    """Recover a single exact debit to the standing price as chips disappear."""
    from .reveal208 import read, _valid_row
    if (prior.status != "ok" or prior.hand_id != hand or prior.street != street
            or not prior.contributions or not prior.stacks or not prior.seats
            or not prior.evidence or not valid(base) or not valid(pot)
            or not prior.valid_until_ns or prior.valid_until_ns < obs.capture_ns
            or not _valid_row(obs,prior) or read(obs,"hero.to_act") is True
            or prior.pot != base+sum(prior.contributions) or pot <= prior.pot):
        return
    labels = read(obs,"hand.action_labels")
    if not isinstance(labels,(tuple,list)) or len(labels)!=9:
        return
    price = max(prior.contributions)
    trial = list(prior.contributions)
    moved = False
    for j, paid in enumerate(prior.contributions):
        if j+1 in frozen:
            if bets[j] != paid:
                return
            continue
        old,new = prior.stacks[j],stacks[j]
        if (seats[j] is not True or prior.seats[j] is not True or not valid(old)
                or not valid(new) or not new or new != read(obs,f"seat.{j+1}.stack")):
            return
        if old != new:
            if (moved or labels[j] not in (None,"call")
                    or old-new != price-paid or old-new != pot-prior.pot):
                return
            trial[j] = price
            moved = True
        if bets[j] not in (None,trial[j]):
            return
    if moved:
        return tuple(trial)


def fold_boundary224(prior, obs, hand, street, bets, stacks, seats, pot, base, frozen, all_in):
    """Prove unchanged dead money at a directly observed fold with a hidden seat."""
    from .reveal208 import read, _valid_row
    labels = read(obs,"hand.action_labels")
    if (not isinstance(labels,(tuple,list)) or len(labels)!=9 or prior.status!="ok"
            or prior.hand_id!=hand or prior.street!=street or not prior.evidence
            or not prior.contributions or not prior.stacks or not prior.seats
            or not valid(base) or prior.pot!=pot or pot!=base+sum(prior.contributions)
            or not prior.valid_until_ns or prior.valid_until_ns < obs.capture_ns
            or not _valid_row(obs,prior)):
        return
    missing = {i for i in range(2,10) if i not in frozen and labels[i-1]=="fold"
               and seats[i-1] is None and prior.seats[i-1] is True}
    if not missing or missing.intersection(all_in):
        return
    for i, amount in enumerate(prior.contributions,1):
        if i in frozen:
            if bets[i-1] != amount:
                return
            continue
        if bets[i-1] not in (None,amount) or read(obs,f"seat.{i}.bet_candidate") not in (None,amount):
            return
        if i in missing:
            old = prior.stacks[i-1]
            if (not valid(old) or old==0 or stacks[i-1] not in (None,old)
                    or read(obs,f"seat.{i}.not_dealt") is True):
                return
        elif (prior.seats[i-1]!=seats[i-1] or prior.stacks[i-1]!=stacks[i-1]
              or (seats[i-1] is not False and not valid(stacks[i-1]))):
            return
    return prior.contributions, tuple(True if i in missing else v for i,v in enumerate(seats,1))


def record_folds(frozen, all_in, observation, street, bets, stacks, seats, collected, pot, prior):
    """Only a direct fold in a balanced frame can retire a money check.

    Freeze *after* validation, so a fold cannot mask a change on its own
    frame. No displayed zero, empty chair or auto-play icon implies a fold.
    """
    if not valid(collected) or not valid(pot) or collected+sum(bets) != pot:
        return
    all_in.update(i for i,(stack,bet) in enumerate(zip(stacks,bets),1)
                  if valid(stack) and stack == 0 and bet > 0)
    field = observation.fields.get("hand.action_labels")
    if (not field or not .78 <= field.confidence <= 1 or "conflict" in (field.reason or "")
            or not isinstance(field.value,(list,tuple)) or len(field.value) != 9):
        return
    for i, label in enumerate(field.value,1):
        if label != "fold" or i in frozen or i in all_in or seats[i-1] is not True:
            continue
        excluded = observation.fields.get(f"seat.{i}.not_dealt")
        if excluded and excluded.value is True:
            continue
        stack = stacks[i-1]
        if stack is None and prior and prior[0][i-1] == bets[i-1]:
            stack = prior[1][i-1]
        if valid(stack) and stack > 0:
            frozen[i] = street, bets[i-1], observation.frame_id


def waiting244(obs, dealer, ante, seats, bets, stacks, pot, collected):
    """Bind a buy-in overlay to a balanced forced-post snapshot, before voluntary play."""
    from .reveal208 import read
    from .seat_rules import blind_seats
    if (type(ante) is not int or ante not in (2,3) or type(dealer) is not int
            or dealer not in range(1,10) or read(obs,"dealer") != dealer
            or any(read(obs,k) for k in ("hand.all_in","hand.side_pot","hand.external_transfers",
                                         "hand.settlement_banner","identity.room_change"))
            or not all(s is True for s in seats) or not all(valid(b) for b in bets)
            or collected != 8*ante or pot != collected+sum(bets)
            or read(obs,"hand.action_labels") != (None,)*9):
        return None
    missing = [n for n in range(1,10) if read(obs,f"seat.{n}.not_dealt") is True]
    if len(missing)!=1 or missing[0] in (dealer,1):
        return None
    seat = missing[0]
    if (obs.fields[f"seat.{seat}.not_dealt"].reason != "buy_in_or_approval_overlay_zero_stack"
            or not valid(stacks[seat-1]) or stacks[seat-1] != 0
            or any(not valid(stack) or stack == 0 for n,stack in enumerate(stacks,1) if n != seat)):
        return None
    sb,bb = blind_seats(dealer,set(range(1,10))-{seat})
    if {n:v for n,v in enumerate(bets,1) if v} == {sb:ante,bb:2*ante}:
        return seat


def crosscheck(previous,hand,street,seats,bets,stacks,hero_turn=None,button_cost=None,*,folded=(),waiting=None):
    """Legacy turn and button arguments are ignored, including on archived frames."""
    if not all(valid(x) for x in bets) or any(x is not None and not valid(x)
             for i,x in enumerate(stacks,1) if i not in folded):
        return "筹码读数格式无效"
    if (previous.status!="ok" or previous.hand_id!=hand or previous.street!=street
            or not previous.seats or not previous.stacks or not previous.contributions
            or any(a!=b for i,(a,b) in enumerate(zip(previous.seats,seats),1) if i not in folded)):
        return None
    # Same-hand, same-street seat conservation, independent of the pot sum.
    # Do not carry any old stack through an occlusion or across a street.
    for i,(occupied,old,current,before,after) in enumerate(zip(
            seats,previous.stacks,stacks,previous.contributions,bets,strict=True),1):
        if i==waiting and before==after==0:
            continue
        if i not in folded and occupied is True and valid(old) and valid(current) and old-current!=after-before:
            return f"{i}号后手变化与本街新增投入冲突"
    return None
