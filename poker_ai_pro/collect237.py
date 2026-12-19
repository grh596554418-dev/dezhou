"""Check the collected amount against a single earlier balanced row."""
from .reveal208 import read, _valid_row, confirmed


def empty_plates(frame, geometry):
    """Positive empty-felt evidence. Missing OCR alone never means zero."""
    import cv2
    from .h5_831 import crop, WAGERS, COMPACT_WAGERS
    for rect in COMPACT_WAGERS if geometry=="compact" else WAGERS:
        hsv = cv2.cvtColor(crop(frame,rect),cv2.COLOR_BGR2HSV)
        if not cv2.inRange(hsv,(66,80,45),(102,255,192)).all():
            return False
    return True


def verify(anchor, observation, scope, hand, board, dealer, hero, seats, stacks,
           pot, base, wagers, folded):
    if not anchor:
        return None
    old, old_scope, prior_base = anchor
    if (old.hand_id != hand or scope != old_scope or dealer != old.dealer
            or old.hero_cards != hero or not _valid_row(observation,old)
            or observation.capture_ns >= old.valid_until_ns or old.evidence == observation.frame_id
            or read(observation,"dealer") != dealer or type(pot) is not int or pot < old.pot
            or tuple(read(observation,f"board.{i}") for i in range(1,6)) != board+(False,)*(5-len(board))
            or not confirmed((old.pot,prior_base,old.contributions))):
        return None
    transition = old.visible_cards != board
    if transition:
        if (not hero or len(board)!={0:3,3:4,4:5}.get(len(old.visible_cards))
                or board[:len(old.visible_cards)]!=old.visible_cards or pot!=old.pot
                or base not in (None,prior_base) or not any(old.contributions)):
            return None
        expected = pot
    else:
        expected = prior_base
    amounts = []
    for n,(before,after,bet) in enumerate(zip(old.stacks,stacks,wagers),1):
        if n in folded:
            if bet != (0 if transition else old.contributions[n-1]):
                return None
            amounts.append(bet)
            continue
        if seats[n-1] is None or seats[n-1] != old.seats[n-1]:
            return None
        if not transition and type(bet) is int and (before is None or after is None):
            if bet < old.contributions[n-1]:
                return None
            amounts.append(bet)
            continue
        if seats[n-1]:
            if type(before) is not int or type(after) is not int or not 0<=after<=before:
                return None
            debit = before-after
        else:
            debit = 0
        candidate = read(observation,f"seat.{n}.bet_candidate")
        if transition:
            if bet is None and read(observation,"hand.empty_wagers237") is True:
                bet = 0
            if debit or candidate not in (None,0) or type(bet) is not int or bet!=0:
                return None
        else:
            if bet is None:
                bet = candidate
            if type(bet) is not int or bet != old.contributions[n-1]+debit:
                return None
        amounts.append(bet)
    if confirmed((pot,expected,amounts)):
        return old.evidence,expected,tuple(amounts)
