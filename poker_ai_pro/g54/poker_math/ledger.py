"""Integer poker ledger. Forced antes are a separate contribution tranche."""

from dataclasses import dataclass

from ..rules import BASELINE


STREETS = ("preflop", "flop", "turn", "river")


def chips(amount, name="amount", minimum=0):
    if type(amount) is not int or amount < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return amount


def seat_number(seat):
    if type(seat) is not int or not 1 <= seat <= BASELINE["seats"]:
        raise ValueError("Seat numbers are integers from 1 to 9.")
    return seat


def blind_unit(big_blind):
    if type(big_blind) is not int or big_blind not in (4, 6):
        raise ValueError("Only the 2/4/2 and 3/6/3 cash ledgers are supported.")
    return big_blind // 2


def drop_refund(wagers, active=None):
    """Close one street in place, including folded money in the matched amount."""
    if len(wagers) < 2:
        raise ValueError("At least two dealt seats required for a refund.")
    if any(type(w) is not int or w < 0 for w in wagers.values()):
        raise ValueError("Refund requires nonnegative integer commitments.")
    top, second = sorted(wagers, key=wagers.get, reverse=True)[:2]
    refund = wagers[top] - wagers[second]
    if refund and active is not None and top not in active:
        raise ValueError("Cannot infer return of unmatched folded chips.")
    wagers[top] -= refund
    return top, refund


@dataclass(frozen=True, slots=True)
class Action:
    street: str
    seat: int
    kind: str
    amount: int | None = None
    semantics: str | None = None


@dataclass(frozen=True, slots=True)
class Entry:
    street: str
    seat: int
    kind: str
    amount: int
    raw_amount: int | None = None
    semantics: str | None = None


@dataclass(frozen=True, slots=True)
class Ledger:
    dealt: tuple[int, ...]
    active: tuple[int, ...]
    entries: tuple[Entry, ...]
    closed: bool
    unresolved: tuple[str, ...]

    @property
    def big_blind(self):
        blinds = [e.amount for e in self.entries if e.kind == "blind"]
        if len(blinds) != 2 or blind_unit(blinds[1]) != blinds[0]:
            raise ValueError("Inconsistent blind entries.")
        return blinds[1]

    def balances(self, *kinds):
        result = dict.fromkeys(self.dealt, 0)
        for entry in self.entries:
            if entry.kind in kinds:
                result[entry.seat] += entry.amount
        return result


def build_ledger(stacks, small_blind_seat, big_blind_seat, actions=(), *,
                 closed=False, big_blind=BASELINE["big_blind"]):
    """Stacks are before forced bets. closed=True declares a complete action feed."""
    unit = blind_unit(big_blind)
    if type(closed) is not bool:
        raise ValueError("Closure must be explicitly true or false.")
    available = {seat_number(seat): chips(amount, "starting stack", unit)
                 for seat, amount in stacks.items()}
    dealt = tuple(sorted(available))
    if not 2 <= len(dealt) <= BASELINE["seats"]:
        raise ValueError("Two to nine dealt players are required.")
    if (any(seat_number(seat) not in available for seat in (small_blind_seat, big_blind_seat))
            or small_blind_seat == big_blind_seat):
        raise ValueError("Small and big blinds require two different dealt seats.")
    entries = []
    active = set(dealt)
    street = STREETS[0]
    contributions = dict.fromkeys(dealt, 0)
    unresolved = []

    def pay(seat, kind, amount, raw=None, semantics=None):
        if amount > available[seat]:
            raise ValueError(f"Seat {seat} cannot fund {kind}. Short forced amounts need verified rules.")
        available[seat] -= amount
        if kind != "ante":
            contributions[seat] += amount
        entries.append(Entry(street, seat, kind, amount, raw, semantics))

    def close_street():
        high, second = sorted(contributions.values(), reverse=True)[:2]
        if len(active) > 1 and any(available[seat] > 0 and contributions[seat] < high for seat in active):
            unresolved.append(f"{street}:unmatched_active_action")
            return False
        if high > second:
            seat = next(seat for seat, total in contributions.items() if total == high)
            if seat not in active:
                unresolved.append(f"{street}:unmatched_folded_wager")
                return False
            seat, refund = drop_refund(contributions, active)
            available[seat] += refund
            entries.append(Entry(street, seat, "refund", refund))
        return True

    for seat in dealt:
        pay(seat, "ante", unit, unit, "incremental")
    pay(small_blind_seat, "blind", unit, unit, "incremental")
    pay(big_blind_seat, "blind", big_blind, big_blind, "incremental")
    for action in actions:
        if action.street not in STREETS or STREETS.index(action.street) < STREETS.index(street):
            raise ValueError("Actions must be in chronological street order.")
        if action.street != street:
            if not close_street():
                break
            street = action.street
            contributions = dict.fromkeys(dealt, 0)
        seat = seat_number(action.seat)
        if len(active) < 2 or seat not in active or not available[seat]:
            raise ValueError(f"Seat {seat} cannot act in the current hand.")
        if action.kind in {"fold", "check"}:
            if action.semantics is not None or action.amount is not None:
                raise ValueError("Fold/check must not carry an amount.")
            if action.kind == "check" and contributions[seat] != max(contributions.values()):
                raise ValueError("Cannot check against an outstanding wager.")
            if action.kind == "fold":
                active.remove(seat)
            entries.append(Entry(street, seat, action.kind, 0))
        elif action.kind == "wager":
            if action.amount is None or action.semantics in {None, "unknown"}:
                unresolved.append(f"{street}:seat_{seat}:wager_amount_or_semantics_unknown")
                break
            raw = chips(action.amount, "wager", minimum=1)
            if action.semantics == "raise_to":
                if raw <= max(contributions.values()):
                    raise ValueError("A raise-to value must exceed the current street wager.")
                increment = raw-contributions[seat]
            elif action.semantics == "incremental":
                increment = raw
                if contributions[seat]+increment < max(contributions.values()) and increment != available[seat]:
                    raise ValueError("A short call must commit the remaining stack.")
            else:
                raise ValueError("Unknown wager semantics.")
            pay(seat, "wager", increment, raw, action.semantics)
        else:
            raise ValueError("Unsupported action kind.")
    if closed and not unresolved:
        close_street()
    if not closed:
        unresolved.append("action_not_closed")
    for seat in dealt:
        paid = sum(e.amount if e.kind != "refund" else -e.amount for e in entries if e.seat == seat)
        if paid + available[seat] != stacks[seat]:
            raise ValueError("Unbalanced seat ledger.")
    return Ledger(dealt, tuple(sorted(active)), tuple(entries), closed and not unresolved, tuple(unresolved))
