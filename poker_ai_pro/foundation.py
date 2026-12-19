"""Stable v1 public API. Strict settlement is the default; simulation hypotheses require opt-in."""
from .seat_rules import after, blind_seats, positions_by_seat, reopened, raise_increment
from .g54.p1_engine import bind_input, LegalActionEngine
from .g54.p1_rules import derive_limits
from .g54.poker_math.cards import best_rank, showdown_ranks, validate_cards
from .g54.poker_math.equity import Combo, equity
from .g54.poker_math.ledger import Action, build_ledger, drop_refund
from .g54.poker_math.settlement import (
    ScenarioRules, ExtraAccount, ExtraEntry, layer_pots, settle, simulation_rules, take_rake,
    split_payout, capped_fee,
)
from .g54.poker_math.squid_round import SquidRound, observed_round, round_value
from .g54.poker_math.value import Branch, incremental_ev, single_pool_call

API_VERSION = 1


def legal_menu(state, replay):
    """Validate the full prefix before publishing possible actions. Not a strategy."""
    bound = bind_input(state, replay)
    return LegalActionEngine().generate(bound, derive_limits(bound))
