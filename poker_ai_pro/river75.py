"""River response constraints using only the respondent's public state and hand."""
from functools import lru_cache
from itertools import combinations

from .g54.poker_math.cards import DECK
from .g54.poker_math.hand_masks import _parts, _rank, mask_rank
from .g54.poker_math.ledger import drop_refund
from .g54.poker_math.settlement import layer_pots, simulation_rules, split_payout, take_rake
from .g54.poker_math.squid_round import PAYMENT_BB_PER_WINNER, SEATS
from .postprior70 import river_edge

_RULES = simulation_rules()


@lru_cache(maxsize=8192)
def _safe_showdown(board, hand):
    """Same sign as river_edge, with early exit for changing rollout boards."""
    if len(board) != 5 or len(hand) != 2:
        raise ValueError("Expected five board and two private cards")
    mine = mask_rank(board + hand)
    if mine[0] < 3:
        # At most two copies of each rank are visible. A pocket pair of
        # any board rank can still make trips against this hand.
        return -1
    ranks = {c[0] for c in board}
    unseen = [c for c in DECK if c not in board and c not in hand]
    unseen.sort(key=lambda c: c[0] not in ranks)
    # mask_rank already validated board and hand. The combinations are
    # distinct legal pairs, so reuse the public masks as mask_showdown does.
    common = _parts(board)
    tied = False
    for pair in combinations(unseen, 2):
        challenger = _rank(*_parts(pair, *common))
        if mine < challenger:
            return -1
        tied |= mine == challenger
    return 0 if tied else 1


def _squid_floor(holders, seat, active, win, bb):
    """Guaranteed transfer gain over folding, under uniform future payer odds.

    A holder cannot improve. A nonholder can win the main pot outright or
    block an award by tying. Folding heads-up to another nonholder guarantees
    that opponent a new award. With more opponents, assume no award on fold.
    Round the lower bound down to whole chips for the integer loss comparison.
    """
    from .dynamic_ev165 import Dynamic
    dynamic = holders if isinstance(holders, Dynamic) else None
    if dynamic:
        if dynamic.forced:
            return 0
        holders = dynamic.holders
    if holders is None or seat in holders:
        return 0
    missing = dynamic.missing if dynamic else len(SEATS) - len(holders)
    rival_award = len(active) == 2 and not holders.intersection(active)
    liability = (dynamic.count if dynamic else len(SEATS)) * PAYMENT_BB_PER_WINNER * bb
    if win:
        return liability // (missing - int(rival_award))
    return liability // (missing * (missing - 1)) if rival_award else 0


def _split_loss_bound(ante, bb):
    """Maximum loss from matched wagers if the respondent ties for best.

    Rake is main-first, capped at 3 BB. Deduct it from the ante first.
    After refunds a layer of height h has at least two contributions per
    chip of height, even if there is only one eligible winner. Fully
    depleted layers therefore cost the respondent at most half their fee.
    Only one layer can be partly charged. With two or more winners the
    loss there is at most ceil(fee/2), including adverse odd-chip order.
    A sole winner keeps at least max(0, 2*h-fee), also enough for the bound.
    """
    return (max(0, 3 * bb - ante) + 1) // 2


def safe_call(board, hand, seat, cost, wagers, active, ante, bb, order, last, *,
              future=False, squid_holders=None):
    """Can this seat continue without losing value relative to folding?

    wagers are gross cumulative contributions before the call, excluding
    antes. active includes all-ins. order starts immediately after the button.
    Never use another seat's drawn hand to decide the response.
    """
    if len(board) != 5 or cost <= 0:
        return False
    edge = (_safe_showdown if future else river_edge)(tuple(board), tuple(hand))
    if edge < 0:
        return False
    win = edge > 0
    extra = _squid_floor(squid_holders, seat, active, win, bb)
    # This bound covers all possible future raises, including a call
    # that is not closing. Do not rely on the caller receiving odd chips.
    if wagers[seat] + extra >= _split_loss_bound(ante, bb):
        return True
    if not last:
        if not win:
            return False
        # The sole winner also recovers all currently matched opposing chips.
        limit = wagers[seat] + cost
        gross = ante + sum(min(x, limit) for x in wagers.values()) + cost
        return gross - 3 * bb + extra >= cost

    # Closing call: use the engine's refund, main-first fee and odd-chip
    # rules. Only aggregate ante matters here. All eligible opponents tying
    # gives the smallest payout, even if some ties cannot coexist.
    final = wagers.copy()
    final[seat] += cost
    drop_refund(final, active)
    pots = layer_pots({seat: ante}, final, active, merge=True)
    _, fees = take_rake(pots, board, _RULES, [], big_blind=bb)
    received = 0
    for pot, fee in zip(pots, fees, strict=True):
        if seat in pot.eligible:
            winners = (seat,) if win else pot.eligible
            received += dict(split_payout(pot.gross, fee, winners, order[-1],
                                          clockwise_order=order))[seat]
    return received + extra >= cost
