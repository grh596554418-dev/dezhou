"""Postflop response depth. All targets here are street totals, excluding antes."""


def depth(seat, live, commits, stacks, due, minimum):
    """Restrict the policy to chips that at least one live opponent can match.

    An opponent already all-in still prices the call. Prior streets' wagers
    do not finance another raise. The public ledger always retains real stacks.
    """
    paid = commits[seat]
    stack = stacks[seat]
    ceiling = None
    for s in live:
        if s != seat:
            amount = commits[s] + stacks[s]
            if ceiling is None or amount>ceiling:
                ceiling=amount
            if amount>=stack+paid:
                break
    if ceiling is None:
        raise ValueError("No live opponent")
    available = stack if ceiling>=stack+paid else ceiling-paid
    if available < due:
        raise ArithmeticError("No opponent covers the call")
    if available == due:
        return available, None
    if minimum is None or available == stack:
        return available, minimum
    return available, min(minimum, paid + available)


def opening_move(action, minimum, ceiling):
    """An effective jam may actually be a bet, even above the covered stack."""
    kind, target = action
    if kind != "ALL_IN":
        return action
    target = max(minimum, target)
    return ("ALL_IN" if target == ceiling else "BET"), target
