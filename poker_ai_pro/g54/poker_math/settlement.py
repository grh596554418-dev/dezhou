"""Layer net wagers, allocate candidate rake once, and settle each eligible pool."""

from dataclasses import dataclass, replace

from ..rules import RAKE_BASELINE, RAKE_POLICIES
from .cards import showdown_ranks, validate_cards
from .ledger import seat_number, blind_unit, chips


EXTRA_KINDS = ("squid", "insurance", "other")


@dataclass(frozen=True, slots=True)
class ScenarioRules:
    label: str | None = None
    eligibility: str = "unknown"
    basis: str = "unknown"
    rounding: str = "unknown"
    allocation: str = "unknown"
    odd_chips: str = "unknown"

    def __post_init__(self):
        allowed = RAKE_POLICIES | {"odd_chips": {"unknown", "clockwise_after_button"}}
        if any(getattr(self, key) not in values for key, values in allowed.items()):
            raise ValueError("Unsupported candidate policy.")
        if any(getattr(self, key) != "unknown" for key in allowed) and (
            not isinstance(self.label, str) or not self.label.strip()
        ):
            raise ValueError("Candidate policies require an explicit scenario label.")


def simulation_rules(rounding="floor"):
    """Explicit hypothesis used for both approximate models. Never a verified policy."""
    return ScenarioRules("Offline scenario", "flop_seen", "eligible_contested", rounding,
                         "main_first", "clockwise_after_button")


@dataclass(frozen=True, slots=True)
class ExtraEntry:
    seat: int
    amount: int  # Positive is received; negative is paid to the external account.
    after_decision: bool | None = None


@dataclass(frozen=True, slots=True)
class ExtraAccount:
    kind: str
    status: str = "unknown"
    evidence: str | None = None
    entries: tuple[ExtraEntry, ...] = ()

    def __post_init__(self):
        if self.kind not in EXTRA_KINDS or self.status not in {"unknown", "known", "not_applicable"}:
            raise ValueError("Invalid external account.")
        if self.status != "unknown" and (not isinstance(self.evidence, str) or not self.evidence.strip()):
            raise ValueError("An external account requires evidence or a named scenario.")
        if self.status != "known" and self.entries:
            raise ValueError("External entries require a known account.")
        for item in self.entries:
            seat_number(item.seat)
            if type(item.amount) is not int or (item.after_decision is not None
                                                and type(item.after_decision) is not bool):
                raise ValueError("External amounts must be signed integer chips.")


@dataclass(frozen=True, slots=True)
class Pot:
    gross: int
    from_level: int
    to_level: int
    contributors: tuple[int, ...]
    eligible: tuple[int, ...]
    ante: int = 0
    rake: int | None = None
    winners: tuple[int, ...] = ()
    payouts: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True, slots=True)
class Settlement:
    assumptions: ScenarioRules
    total_in: int
    refunds: tuple[tuple[int, int], ...]
    pots: tuple[Pot, ...]
    rake_total: int | None
    payouts: tuple[tuple[int, int], ...] | None
    extras: tuple[ExtraAccount, ...]
    unresolved: tuple[str, ...]
    gross_residual: int | None
    net_residual: int | None


def layer_pots(antes, wagers, active, *, merge=False):
    """Raw contribution layers for diagnostics. Merge equal eligibility for settlement."""
    active = tuple(sorted(active))
    if not active or len(set(active)) != len(active) or not set(active).issubset(wagers):
        raise ValueError("Invalid active roster.")
    if any(type(x) is not int or x < 0 for row in (antes,wagers) for x in row.values()):
        raise ValueError("Only nonnegative integer chips may enter a pot.")
    pots = []
    total_ante = sum(antes.values())
    lower = 0
    for upper in sorted(set(wagers.values())-{0}):
        contributors = tuple(sorted(seat for seat, amount in wagers.items() if amount >= upper))
        eligible = tuple(seat for seat in contributors if seat in active)
        amount = (upper-lower)*len(contributors)
        if merge and pots and pots[-1].eligible == eligible:
            # A dead wager at an intermediate level does not create another odd chip.
            pots[-1] = replace(pots[-1], gross=pots[-1].gross + amount, to_level=upper)
        else:
            pots.append(Pot(amount, lower, upper, contributors, eligible))
        lower = upper
    ante_pot = Pot(total_ante, 0, 0, tuple(sorted(antes)), tuple(active), ante=total_ante)
    if total_ante and pots and pots[0].eligible == ante_pot.eligible:
        pots[0] = replace(pots[0], gross=pots[0].gross+total_ante, ante=total_ante,
                          contributors=ante_pot.contributors)
    elif total_ante:
        pots.insert(0, ante_pot)
    return tuple(pots)


def capped_fee(gross, big_blind, rounding):
    """Only after eligibility and basis are established. No inferred rounding."""
    chips(gross)
    blind_unit(big_blind)
    if rounding not in RAKE_POLICIES["rounding"]:
        raise ValueError("Unsupported rounding")
    cap = 3 * big_blind
    quotient, remainder = divmod(gross * RAKE_BASELINE["rate_bps"], 10_000)
    if quotient >= cap:
        return cap
    if not remainder or rounding == "floor":
        return quotient
    if rounding == "unknown":
        return None
    return quotient + int(rounding == "ceil" or remainder >= 5000)


def take_rake(pots, board, rules, issues, *, big_blind=6):
    blind_unit(big_blind)
    if rules.eligibility == "unknown" or rules.eligibility == "flop_seen" and board is None:
        issues.append("rake_eligibility_unknown")
        return None, None
    if rules.eligibility == "flop_seen" and len(board) < 3:
        return 0, (0,)*len(pots)
    if rules.basis == "unknown":
        issues.append("rake_basis_unknown")
        return None, None
    gross = sum(pot.gross for pot in pots)
    total = capped_fee(gross,big_blind,rules.rounding)
    if total is None:
        issues.append("rake_rounding_unknown")
        return None, None
    if not total:
        return total, (0,)*len(pots)
    if len(pots) == 1:
        return total, (total,)
    if rules.allocation == "unknown":
        issues.append("rake_allocation_unknown")
        return total, None
    if rules.allocation == "main_first":
        left = total
        amounts = []
        for pot in pots:
            amount = min(left, pot.gross)
            amounts.append(amount)
            left -= amount
    else:
        parts = [divmod(total*pot.gross, gross) for pot in pots]
        amounts = [whole for whole, _ in parts]
        # Stable pool order breaks equal remainders for this candidate policy.
        order = sorted(range(len(pots)), key=lambda index: (-parts[index][1], index))
        for index in order[:total-sum(amounts)]:
            amounts[index] += 1
    return total, tuple(amounts)


def pot_winners(pot, ranks):
    if len(pot.eligible) <= 1:
        return pot.eligible
    if not all(seat in ranks for seat in pot.eligible):
        return ()
    best = max(ranks[seat] for seat in pot.eligible)
    return tuple(seat for seat in pot.eligible if ranks[seat] == best)


def split_payout(gross, fee, winners, button, *, clockwise_order=None):
    """Optional mapped screen order starts after the button. Numeric seats default to increasing."""
    if (not winners or chips(fee) > chips(gross)
            or len({seat_number(seat) for seat in winners}) != len(winners)):
        raise ValueError("Invalid pot payout.")
    share, odd = divmod(gross-fee, len(winners))
    order = winners
    if odd:
        seat_number(button)
        if clockwise_order is None:
            order = sorted(winners, key=lambda seat: (seat-button-1) % 9)
        else:
            order = [seat for seat in clockwise_order if seat in winners]
            if len(order) != len(winners) or set(order) != set(winners):
                raise ValueError("Screen order must include every winner once.")
    return tuple((seat, share+int(i < odd)) for i, seat in enumerate(order))


def payout(pots, fees, ranks, button, hero, *, clockwise_order=None):
    total = 0
    for pot, fee in zip(pots, fees, strict=True):
        winners = pot_winners(pot, ranks)
        if not winners:
            raise ValueError("Incomplete showdown.")
        if hero in winners:
            total += dict(split_payout(pot.gross, fee, winners, button,
                                       clockwise_order=clockwise_order))[hero]
    return total


def settle(ledger, *, board=None, holes=None, rules=None, button=None, extras=(),
           clockwise_order=None):
    rules = ScenarioRules() if rules is None else rules
    holes = {} if holes is None else {seat_number(seat): validate_cards(cards) for seat, cards in holes.items()}
    board = None if board is None else validate_cards(board)
    if board is not None and len(board) not in (0, 3, 4, 5):
        raise ValueError("Known board must have zero, three, four, or five cards.")
    if any(seat not in ledger.dealt or len(cards) != 2 for seat, cards in holes.items()):
        raise ValueError("Shown hands must have two cards and belong to dealt seats.")
    validate_cards((*(board or ()), *(card for cards in holes.values() for card in cards)))
    if button is not None:
        seat_number(button)

    supplied = {}
    for account in extras:
        if account.kind in supplied or any(entry.seat not in ledger.dealt for entry in account.entries):
            raise ValueError("External accounts must be unique and use dealt seats.")
        supplied[account.kind] = account
    accounts = tuple(supplied.get(kind, ExtraAccount(kind)) for kind in EXTRA_KINDS)
    issues = list(ledger.unresolved)
    issues.extend(f"{account.kind}_unknown" for account in accounts if account.status == "unknown")
    antes = ledger.balances("ante")
    gross_wagers = ledger.balances("blind", "wager")
    refunds = ledger.balances("refund")
    total_in = sum(antes.values())+sum(gross_wagers.values())
    refunded = tuple((seat, amount) for seat, amount in refunds.items() if amount)
    if not ledger.closed:
        return Settlement(rules, total_in, refunded, (), None, None, accounts,
                          tuple(issues), None, None)
    wagers = {seat: amount-refunds[seat] for seat, amount in gross_wagers.items()}
    if any(amount < 0 for amount in wagers.values()):
        raise ValueError("Refund exceeds wagers.")
    pots = layer_pots(antes, wagers, ledger.active, merge=True)
    gross_residual = total_in-sum(refunds.values())-sum(pot.gross for pot in pots)
    if gross_residual:
        raise ValueError("Gross ledger does not conserve chips.")
    rake, allocations = take_rake(pots, board, rules, issues, big_blind=ledger.big_blind)
    ranks = showdown_ranks(board, holes) if board is not None and len(board) == 5 else {}
    final = []
    for index, pot in enumerate(pots):
        winners = pot_winners(pot, ranks)
        if not winners:
            issues.append(f"pot_{index+1}_{'showdown_unknown' if pot.eligible else 'no_eligible_seat'}")
        pot_rake = allocations[index] if allocations is not None else None
        payouts = None
        if winners and pot_rake is not None:
            odd = (pot.gross-pot_rake) % len(winners)
            if odd and (rules.odd_chips == "unknown" or button is None):
                issues.append(f"pot_{index+1}_odd_chip_policy_or_button_unknown")
            else:
                payouts = split_payout(pot.gross, pot_rake, winners, button, clockwise_order=clockwise_order)
                if sum(amount for _, amount in payouts)+pot_rake != pot.gross:
                    raise ValueError("A pool does not conserve chips.")
        final.append(replace(pot, rake=pot_rake, winners=winners, payouts=payouts))
    payouts = None
    net_residual = None
    if rake is not None and all(pot.payouts is not None for pot in final):
        awards = dict.fromkeys(ledger.dealt, 0)
        for pot in final:
            for seat, amount in pot.payouts:
                awards[seat] += amount
        payouts = tuple((seat, amount) for seat, amount in awards.items() if amount)
        net_residual = total_in-sum(refunds.values())-rake-sum(awards.values())
        if net_residual:
            raise ValueError("Net ledger does not conserve chips.")
    return Settlement(rules, total_in, refunded, tuple(final), rake, payouts, accounts,
                      tuple(issues), gross_residual, net_residual)
