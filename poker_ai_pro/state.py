"""Conservative state transitions on an ordered media timeline."""

from dataclasses import asdict, dataclass, replace


STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


@dataclass(frozen=True, slots=True)
class TableState:
    revision: int
    status: str
    evidence: str | None = None
    table_id: str | None = None
    hand_id: str | None = None
    street: str | None = None
    dealer: int | None = None
    visible_cards: tuple | None = None
    hero_cards: tuple | None = None
    pot: int | None = None
    seats: tuple | None = None
    contributions: tuple | None = None
    stacks: tuple | None = None
    squid_remaining: int | None = None
    squid_owners: tuple | None = None
    actor: int | None = None
    hero_to_act: bool | None = None
    legal_actions: tuple | None = None
    valid_until_ns: int | None = None
    names: tuple | None = None
    wager_evidence: tuple = ()
    absent_contributions: tuple = ()
    hand_start_kind: str | None = None
    money_conflict: str | None = None
    folded217: tuple = ()
    all_in220: tuple = ()
    prior_folds220: tuple = ()
    locked219: tuple = ()
    sources219: tuple = ()
    fold_source224: str | None = None
    closing_source228: str | None = None
    collected237: tuple = ()


@dataclass(frozen=True, slots=True)
class WagerEvidence:
    seat: int
    street: str
    amount: int
    frame: str
    basis: str = "visible_reconciled"


@dataclass(frozen=True, slots=True)
class HandContext:
    table: tuple[str, str]
    dealer: int
    board: tuple
    hand_id: str
    hero: tuple | None


def recover_stack_wagers(pot, collected, previous_bets, previous_stacks, bets, stacks, labels):
    """Recover unread wagers only when the full street balance independently agrees."""
    if pot is None or collected is None or not labels:
        return None
    # A sole fully spent stack can confirm a hidden all-in even if the
    # action ribbon is absent. The independently read pot must still balance.
    movements = [i for i,(old,new) in enumerate(zip(previous_stacks,stacks))
                 if old is not None and new is not None and old!=new]
    trial = []
    for seat, (before, old_stack, visible, new_stack, action) in enumerate(zip(
            previous_bets, previous_stacks, bets, stacks, labels)):
        if old_stack is None or new_stack is None:
            if visible is None:
                return None
            trial.append(visible)
            continue
        change = old_stack-new_stack
        confirmed_zero = (movements==[seat] and old_stack>0 and new_stack==0 and action is None)
        if change < 0 or (change and not confirmed_zero
                          and action not in {"bet", "call", "raise", "allin", "all_in"}):
            return None
        expected = before+change
        if visible is not None and visible != expected:
            return None
        trial.append(expected)
    if len(trial) != 9 or collected+sum(trial) != pot:
        return None
    return tuple(trial)


class StateTracker:
    def __init__(self, ttl_ns=2_000_000_000, *, require_table_id=True, game=None, ante=None,
                 panel_folds=False):
        self.panel_folds = panel_folds and not require_table_id
        self._reveal246 = None
        self._fixed219 = {}
        self._scope219 = None
        self._pot219 = None
        self.fold_amounts217 = {}
        self.all_in217 = set()
        self.confirmed_all_in220 = set()
        self._proof220 = ()
        from .squid86 import SquidEvidence
        self.squid_evidence = SquidEvidence(ttl_ns) if game in (None, "classic-squid") else None
        self.squid_evidence86 = None
        self.squid_conflict101 = None
        from .eligibility140 import Eligibility
        self._round140 = Eligibility(ttl_ns)
        self.eligibility140 = None
        self.ante = ante
        self.game139 = game
        self.rules139 = None
        from .hero60 import HeroEvidence
        self.hero_evidence = HeroEvidence()
        self.require_table_id = require_table_id
        if ttl_ns <= 0:
            raise ValueError("ttl_ns must be positive")
        self.ttl_ns = ttl_ns
        self.state = TableState(0, "empty")
        self._confirmed137 = None
        self.waiting244 = None
        self.last_ns = None
        self.source = None
        self.context = None
        self.pending = None
        self.hand_number = 0
        self.wager_evidence = []
        self.street_wagers = {}
        self.collected = {}
        self.balanced = {}
        self.settlement = None
        self.settled_table = None
        self.last_table_ns = self.pending_since = None
        self.pending_had_posts = False
        self.pending_opening_money = None
        self._anchor237 = None

    def _clear(self, status, evidence=None, *, forget=True, pending_observation=None):
        if status != "awaiting_confirmation" or forget:
            self._anchor237 = None
        self.eligibility140 = None
        if self.panel_folds and (forget or status not in ("awaiting_confirmation","board_in_transition",
                                                        "key_field_unconfirmed","amount_unconfirmed")):
            self._fixed219.clear()
            self._pot219 = None
        if forget:
            self._round140.reset()
            self.waiting244 = None
            self.fold_amounts217.clear()
            self.all_in217.clear()
            self.confirmed_all_in220.clear()
        elif status!="awaiting_confirmation":
            self._round140.anchor = None
        self._confirmed137 = None
        self.squid_evidence86 = None
        self._proof220 = ()
        if self.squid_evidence is not None:
            if pending_observation is None:
                self.squid_evidence.clear()
            else:
                self.squid_evidence.pending(*pending_observation)
        self.hero_evidence.clear()
        self.state = TableState(self.state.revision+1, status, evidence)
        self.pending = self.pending_since = None
        self.pending_had_posts = False
        self.pending_opening_money = None
        if forget:
            self.context = None
            self.settlement = None
            self.settled_table = None
            self.last_table_ns = None
        return self.state

    def invalidate(self, status):
        if status=="new_capture":
            self.rules139 = None
        return self._clear(status)

    def accept_folds217(self, state, result):
        """Remember proven route folds (including auto-play) for future frames only."""
        if (not self.panel_folds or not isinstance(result,dict) or state.status!="ok"
                or not state.hand_id or not state.evidence or not state.contributions
                or state.evidence != self.state.evidence or state.hand_id != self.state.hand_id
                or result.get("ledger_status")!="READY" or not result.get("legal_actions")):
            return False
        from .g54.p1_engine import _fingerprint
        try:
            snap = result["input_snapshot"]
            seen, replay = snap["state"], snap["replay"]
            row = replay["participants215"]
            folded = set(row["folded"])
            if (not row["complete"] or row["hand_id"]!=state.hand_id
                    or seen["hand_id"]!=state.hand_id or seen["evidence"]!=state.evidence
                    or seen["revision"]!=state.revision or seen["street"]!=state.street
                    or seen["pot"]!=state.pot or tuple(seen["contributions"])!=state.contributions
                    or any(a["legality_status"]!="VERIFIED" for a in result["legal_actions"])
                    or folded != {a["seat"] for a in replay["panel_route"] if a["kind"]=="fold"}
                    or not folded <= set(row["dealt"]) or folded & self.all_in217
                    or any(type(s) is not int or not 1<=s<=9 for s in folded)
                    or _fingerprint(snap)!=result["input_snapshot_hash"]):
                return False
        except (KeyError,TypeError,ValueError):
            return False
        for seat in folded:
            self.fold_amounts217.setdefault(seat,(state.street,state.contributions[seat-1],state.evidence))
        self.confirmed_all_in220.update(seat for seat in row.get("all_in", ())
                                        if seat in self.all_in217 and seat not in folded)
        # The frozen left frame predates the validated engine response. The
        # next frame can reference its proof but cannot move a later fold back.
        self._proof220 = (state.evidence, tuple(sorted(folded)))
        return True

    def snapshot(self, now_ns):
        if self.state.valid_until_ns is not None and now_ns >= self.state.valid_until_ns:
            return self._clear("expired")
        if (self.last_ns is not None and now_ns-self.last_ns >= self.ttl_ns
                and (self.context is not None or self.pending is not None)):
            return self._clear("expired")
        return self.state

    def _hero_badge(self, observation, table, hand, audit, prior, value):
        """Keep same-hand direct evidence separate from the unmodified captured badge."""
        from .hero60 import KEY, COVERED
        from .squid86 import BADGES

        if audit["reason"] not in ("all_visible", "nine_dealt_unconfirmed", "one_obscured_conservation"):
            self.hero_evidence.clear()
            return
        identity = value("identity.table_id")
        if table and identity and table != identity:
            self.hero_evidence.clear()
            return
        room = table or identity
        if (not prior or prior["remaining"] != audit["remaining"] or prior["hand"] != hand
                or prior.get("room") != room):
            self.hero_evidence.clear()
        audit["room"] = room
        copy = replace(observation, fields=observation.fields.copy())
        self.hero_evidence.update(copy, room, hand)
        raw = observation.fields.get(KEY)
        if (not raw or raw.value is not None or raw.reason != COVERED
                or self.hero_evidence.evidence is None):
            return
        old = copy.fields[KEY]
        if old.value not in BADGES or not old.reason.startswith("covered_bottom_badge_same_hand_from:"):
            return
        if audit["reason"] == "one_obscured_conservation":
            if old.value != audit["owners"][0]:
                audit.update(owners=(None, *audit["owners"][1:]), recoveries=[], reason="holder_conflict")
                self.hero_evidence.clear()
                self.squid_evidence.clear()
            return
        # No new inference from headcount. The prior badge must have been directly
        # visible in this hand, and every other badge must still agree with the counter.
        owners = (old.value, *audit["owners"][1:])
        if any(owner not in BADGES or observation.fields[f"squid.seat.{seat}"].reason not in BADGES[owner]
               for seat, owner in enumerate(owners[1:], 2)):
            self.hero_evidence.clear()
            return
        if owners.count("present") + audit["remaining"] != 8:
            # The later nine-player ledger must not override an observed
            # same-hand hero badge that contradicts this frame's counter.
            audit.update(reason="holder_conflict", conflict_frame=self.hero_evidence.evidence[1])
            self.hero_evidence.clear()
            self.squid_evidence.clear()
            return
        stamp, frame, direct, _ = self.hero_evidence.evidence
        reason = "same_hand_hero_badge"
        audit.update(owners=owners, reason=reason, recoveries=[dict(
            seat=1, value=old.value, reason=reason, raw=asdict(raw), source_frame=frame,
            source_ns=stamp, source_badge=asdict(direct))])

    def _guard_badge_conflict(self, observation, audit, raw):
        """An intervening unreadable frame cannot clear a same-hand contradiction."""
        from .squid86 import BADGES
        reason = audit["reason"]
        if reason in ("holder_conflict", "counter_badge_conflict"):
            self.squid_conflict101 = (reason, audit.get("conflict_frame", observation.frame_id))
        elif self.squid_conflict101 is not None:
            # SquidEvidence already checked occupation, counter, surface and
            # settlement before either of these outcomes. Require direct reads
            # for *all* nine badges even if conservation could fill one gap.
            if (reason in ("all_visible","nine_dealt_unconfirmed")
                    and raw.count("present")+audit["remaining"]==8
                    and all(owner in BADGES and observation.fields[f"squid.seat.{s}"].reason in BADGES[owner]
                            and observation.fields[f"squid.seat.{s}"].confidence <= 1
                            for s,owner in enumerate(raw,1))):
                self.squid_conflict101 = None
                return
            reason, source = self.squid_conflict101
            audit.update(reason=reason, conflict_frame=source, recoveries=[], owners=raw)
        if self.squid_conflict101 is not None:
            self.hero_evidence.clear()
            self.squid_evidence.clear()

    def apply(self, observation, now_ns=None):
        captured = observation.capture_ns
        now = captured if now_ns is None else now_ns
        if self.source == observation.source_id and self.last_ns is not None and captured <= self.last_ns:
            return self.snapshot(now)
        if self.source != observation.source_id:
            self._anchor237 = None
            self._fixed219.clear()
            self._scope219 = self._pot219 = None
            self.rules139 = None
            if self.squid_evidence is not None:
                self.squid_evidence.clear()
            self.context = self.pending = None
            self.settlement = self.settled_table = None
            self._round140.reset()
            self.source = observation.source_id
            self.last_ns = self.last_table_ns = None
        had_gap = self.last_ns is not None and captured-self.last_ns >= self.ttl_ns
        if had_gap and self.panel_folds:
            self._anchor237 = None
            self._fixed219.clear()
            self._pot219 = None
        self.last_ns = captured
        if now >= captured+self.ttl_ns:
            return self._clear("expired", observation.frame_id)
        desktop = not self.require_table_id
        retained = desktop and self.last_table_ns is not None and captured-self.last_table_ns<6*self.ttl_ns
        surface = observation.fields.get("surface")
        left = surface is not None and surface.value=="lobby" and surface.confidence>=.78
        if had_gap and self.squid_evidence is not None:
            self.squid_evidence.clear()
            self.hero_evidence.clear()
        if had_gap and not retained:
            self.context = self.pending = None
            self.settlement = self.settled_table = None
        if left:
            self.rules139 = None
            return self._clear("lobby", observation.frame_id)
        if observation.status != "ok":
            return self._clear(observation.status, observation.frame_id,
                               forget=not retained and observation.status != "table_layout_unconfirmed")

        def value(key):
            field = observation.fields.get(key)
            return field.value if field is not None and field.confidence >= .78 else None

        table, dealer = value("table_id"), value("dealer")
        if table is None and (self.require_table_id or value("surface") != "table"):
            return self._clear("table_unconfirmed", observation.frame_id, forget=desktop and not retained)
        if desktop:
            self.last_table_ns = captured
        table_key = (table, observation.calibration_id)
        if self.panel_folds:
            room = value("identity.table_id")
            prior_scope = self._scope219
            if (not prior_scope or prior_scope[0] != table_key or value("identity.room_change") is True
                    or room and prior_scope[1] and room != prior_scope[1]):
                self._fixed219.clear()
                self._pot219 = self.rules139 = None
                if prior_scope is not None:
                    self.context = self.pending = None
                self._scope219 = (table_key, room)
            elif room:
                self._scope219 = (table_key, room)
            if (value("hand.squid_settlement_animation") or value("hand.external_transfers")
                    or value("surface")!="table"):
                self._fixed219.clear()
                if value("hand.settlement_banner") is not True:
                    return self._clear("settlement_candidate",observation.frame_id,forget=False)
        if self.settled_table is not None and self.settled_table != table_key:
            self.settlement = self.settled_table = None
        if value("hand.settlement_banner") is True:
            if self.settlement and self.settlement[0] == table_key and captured-self.settlement[1] < self.ttl_ns:
                self.settled_table = table_key
            self.settlement = table_key, captured
            return self._clear("hand_settled" if self.settled_table else "settlement_candidate",
                               observation.frame_id, forget=False)
        self.settlement = None
        if desktop:
            from .rules139 import inspect
            prior_rules = self.rules139
            self.rules139 = inspect(observation,self.ante,self.game139,prior_rules)
            if self.panel_folds and self.rules139["status"]=="unknown" and (
                    prior_rules and prior_rules["status"]=="matched"):
                self.rules139 = dict(prior_rules, carried219=True)
            elif self.panel_folds and self.rules139["status"]=="matched":
                self.rules139["source219"] = observation.frame_id
            if self.rules139["status"]=="conflict":
                return self._clear("table_rules_conflict",observation.frame_id)
        if self.context and self.context.table != table_key:
            self.context = self.pending = None
        if self.pending and self.pending[0] != table_key:
            self.pending = None
        inherited = {}
        if self.panel_folds:
            from .lock219 import reuse
            inherited = reuse(self, observation, value, table_key)
            dealer = inherited.get("dealer",dealer)
        board_slots = tuple(inherited.get(f"board.{index}",value(f"board.{index}")) for index in range(1, 6))
        prior246, self._reveal246 = self._reveal246, None
        if self.panel_folds and self.context and not had_gap:
            partial_flop = (not self.context.board and isinstance(board_slots[0],str)
                            and board_slots[1:]==(False,)*4)
            partial_river = len(self.context.board)==4 and board_slots==self.context.board+(None,)
            if partial_flop or partial_river:
                self._reveal246 = observation
        if dealer is None or any(card is None for card in board_slots):
            return self._clear("key_field_unconfirmed", observation.frame_id, forget=False)
        board = tuple(card for card in board_slots if isinstance(card, str))
        count = len(board)
        if count not in STREETS or board_slots != board+(False,)*(5-count):
            return self._clear("board_in_transition", observation.frame_id, forget=False)
        reopening = self.settled_table == table_key
        if reopening and (board or type(value("pot.total")) is not int or value("pot.total") <= 0):
            return self._clear("hand_settled", observation.frame_id, forget=False)

        hero_slots = tuple(inherited.get(f"hero.{index}",value(f"hero.{index}")) for index in (1, 2))
        if self.panel_folds:
            from .g54.poker_math.cards import validate_cards
            try:
                validate_cards(board+tuple(c for c in hero_slots if isinstance(c,str)))
            except ValueError:
                return self._clear("card_conflict",observation.frame_id,forget=False)
        hero = hero_slots if all(isinstance(card, str) for card in hero_slots) else None
        previous = self.context
        same_seat = previous is not None and previous.dealer == dealer
        board_reset = same_seat and not board and bool(previous.board)
        hero_changed = same_seat and hero is not None and previous.hero is not None and hero != previous.hero
        if reopening and same_seat and not board_reset and not hero_changed:
            return self._clear("hand_settled", observation.frame_id, forget=False)
        opening_posted = False
        if desktop and not board:
            unit = self.ante if self.ante in (2,3) else 3
            collected = value("pot.collected")
            bets = tuple(value(f"seat.{seat}.bet") for seat in range(1,10))
            opening_posted = (type(collected) is int and 2*unit<=collected<=9*unit and collected%unit==0
                              and all(type(amount) is int for amount in bets)
                              and sorted(amount for amount in bets if amount)==[unit,2*unit]
                              and value("pot.total")==collected+3*unit)
            balanced_open = (type(collected) is int and 2*unit<=collected<=9*unit and collected%unit==0
                             and all(type(amount) is int for amount in bets)
                             and value("pot.total")==collected+sum(bets))
            fingerprint = (table_key,dealer,(),None)
            same_candidate = (self.pending==fingerprint and self.pending_since is not None
                              and captured-self.pending_since<=3*self.ttl_ns)
            if same_candidate and self.pending_opening_money and balanced_open:
                old_base, old_bets = self.pending_opening_money
                opening_posted = opening_posted or (collected==old_base
                    and all(new>=old for new,old in zip(bets,old_bets)))
            if same_candidate and self.pending_opening_money and value("hero.card_backs") is True:
                old_base,old_bets=self.pending_opening_money
                total=value("pot.total")
                opening_posted = opening_posted or (
                    collected==old_base and type(total) is int and total>=old_base+sum(old_bets))
            # A new deal can first be readable after one or more limps.
            # Require a retained prior hand, rotated dealer, verified physical posts
            # and current dealt-card evidence before treating it as an opening.
            occupied = tuple(value(f"seat.{seat}.occupied") for seat in range(1,10))
            dealt = {seat for seat, present in enumerate(occupied,1) if present is True}
            if (previous is not None and not same_seat and balanced_open
                    and dealer in dealt and len(dealt)>=2 and len(dealt)*unit==collected
                    and None not in occupied and all(amount in (0,unit,2*unit) for amount in bets)
                    and (value("hero.card_backs") is True or hero is not None and hero!=previous.hero)):
                clockwise = [seat for offset in range(1,10) if (seat:=(dealer-offset-1)%9+1) in dealt]
                sb,bb = (dealer,clockwise[0]) if len(dealt)==2 else clockwise[:2]
                opening_posted = opening_posted or (bets[sb-1] in (unit,2*unit) and bets[bb-1]==2*unit
                    and all(seat in dealt for seat,amount in enumerate(bets,1) if amount))
            opening_transition = (previous is not None and bool(previous.board) and not same_seat
                                  and hero is not None and hero!=previous.hero and balanced_open
                                  and sum(bets)>=3*unit)
            if (previous is None or not same_seat or board_reset or reopening) and not (
                    opening_posted or (hero and type(value("pot.total")) is int and value("pot.total")>0)):
                pending, since, posts = self.pending, self.pending_since, self.pending_had_posts
                money = self.pending_opening_money
                cleared = self._clear("opening_evidence_unconfirmed", observation.frame_id, forget=False)
                if same_candidate:
                    self.pending, self.pending_since, self.pending_had_posts = pending, since, posts
                    self.pending_opening_money = money
                return cleared
            opening_posted = opening_posted or opening_transition
        new_hand = reopening or not same_seat or board_reset or (hero_changed and not desktop)
        if desktop and hero_changed and not board and not new_hand:
            return self._clear("hero_conflict_without_new_deal", observation.frame_id, forget=False)
        if not same_seat and previous is not None and board:
            return self._clear("dealer_change_with_board", observation.frame_id, forget=not desktop)
        if hero_changed and board:
            # A conflicting OCR reading cannot establish a new hand on a continuing board.
            return self._clear("hero_change_with_board", observation.frame_id, forget=False)
        if (not self.panel_folds and hero is None and same_seat and board and previous.hero is not None
                and not any(card is False for card in hero_slots)
                and all(card is None or card==confirmed for card,confirmed in zip(hero_slots,previous.hero))
                and not set(previous.hero).intersection(board)):
            hero = previous.hero
        if not new_hand and board[:len(previous.board)] != previous.board:
            return self._clear("board_conflict", observation.frame_id, forget=False)

        fingerprint = (table_key, dealer, board, None if desktop else hero)
        if new_hand or board != previous.board:
            from .reveal246 import completed
            confirmed246 = (not new_hand and self.panel_folds and not had_gap and prior246
                            and prior246.frame_id==self.state.evidence
                            and self.state.status in ("board_in_transition","key_field_unconfirmed")
                            and completed(prior246,observation,previous,board,self.ttl_ns))
            if (self.pending != fingerprint or self.pending_since is None
                    or captured-self.pending_since>3*self.ttl_ns) and not confirmed246:
                cleared = self._clear("awaiting_confirmation", observation.frame_id, forget=False,
                                      pending_observation=(observation, table))
                self.pending, self.pending_since, self.pending_had_posts = fingerprint, captured, opening_posted
                if opening_posted and desktop and not board:
                    self.pending_opening_money = collected,bets
                return cleared
            opening_posted = opening_posted or self.pending_had_posts
        self.pending = self.pending_since = None
        self.pending_had_posts = False
        self.pending_opening_money = None
        if new_hand:
            self.squid_conflict101 = None
            self.hand_number += 1
            self.settled_table = None
        hand = f"{self.source}:{self.hand_number}" if new_hand else previous.hand_id
        if self.squid_evidence is None:
            self.hero_evidence.update(observation, table, hand)
        self.context = HandContext(table_key, dealer, board, hand,
                                   hero or (previous.hero if not new_hand else None))
        if self.panel_folds:
            if new_hand:
                self._fixed219.clear()
                self._pot219 = None
        if new_hand:
            self.wager_evidence.clear()
            self.waiting244 = None
            self._anchor237 = None
            self._proof220 = ()
            self.fold_amounts217.clear()
            self.all_in217.clear()
            self.confirmed_all_in220.clear()
            self.street_wagers.clear()
            self.collected.clear()
            self.balanced.clear()
        street = STREETS[count]
        pot = value("pot.total")
        bets = tuple(value(f"seat.{index}.bet") for index in range(1, 10))
        seats = tuple(value(f"seat.{index}.occupied") for index in range(1, 10))
        stacks = tuple(value(f"seat.{index}.stack") for index in range(1, 10))
        collected = value("pot.collected")
        # Preserve the accepted contribution on the fold street only. A new
        # street has already collected it. Never write into the observation.
        frozen = self.fold_amounts217
        fold_source = None
        proof_seats = seats
        if frozen:
            bets = tuple((frozen[i][1] if frozen[i][0] == street else 0)
                         if i in frozen else bet for i,bet in enumerate(bets,1))
        proof237 = ()
        base_changed = False
        if self.panel_folds and desktop and self._anchor237:
            from .collect237 import verify
            old,scope,prior_base = self._anchor237
            base_changed = (scope==self._scope219 and old.hand_id==hand and old.street==street
                            and captured<old.valid_until_ns and collected not in (None,prior_base))
            if collected is None or old.street!=street:
                checked = verify(self._anchor237, observation, self._scope219, hand, board,
                                 dealer, hero, seats, stacks, pot, collected, bets, frozen)
                if checked:
                    source, collected, bets = checked
                    proof237 = (source,collected,value("pot.collected"))
        if self.panel_folds and desktop and self.collected.get(street) == collected:
            from .money137 import fold_boundary224
            proof = fold_boundary224(self.state, observation, hand, street, bets, stacks,
                                     seats, pot, collected, frozen, self.all_in217)
            if proof:
                bets, proof_seats = proof
                fold_source = self.state.evidence
        departed = tuple(entry for (phase, seat), entry in self.street_wagers.items()
                         if phase == street and seats[seat-1] is False)
        by_seat = {entry.seat: entry.amount for entry in departed}
        money_ok = pot is not None and all(bet is not None for bet in bets)
        money_conflict = None
        if desktop and money_ok:
            base = collected if collected is not None or self.panel_folds else self.collected.get(street)
            if base is not None and pot!=base+sum(bets):
                money_ok = False
                money_conflict = f"{street}: pot {pot}, collected {base}, wagers {sum(bets)}, difference {pot-base-sum(bets)}"

        recovered = False
        if not money_ok and departed and collected is not None and collected == self.collected.get(street):
            # Only recover a uniquely balanced street with a confirmed prior amount for departed seats.
            digits = tuple(value(f"seat.{seat}.bet_candidate") for seat in range(1, 10))
            last_bets, last_stacks = self.balanced[street]
            trial = tuple(by_seat.get(index+1) if index+1 in by_seat else
                          bets[index] if bets[index] is not None else
                          0 if digits[index] is None and (
                              seats[index] is False or last_bets[index] == 0
                              and stacks[index] is not None and stacks[index] == last_stacks[index])
                          else digits[index] for index in range(9))
            # An occupied seat with no readable amount remains unknown.
            deltas_agree = all(before is None or after is None or amount is None or index+1 in by_seat or index+1 in frozen
                               or before-after == amount-last_bets[index]
                               for index, (before, after, amount) in enumerate(zip(last_stacks, stacks, trial)))
            if pot is not None and deltas_agree and all(amount is not None for amount in trial) and collected+sum(trial) == pot:
                bets, money_ok, recovered = trial, True, True
        recovered_from_stacks = False
        if not money_ok and street in self.balanced and collected == self.collected.get(street):
            last_bets, last_stacks = self.balanced[street]
            usable = tuple(None if i in frozen else n for i,n in enumerate(stacks,1)) if frozen else stacks
            trial = recover_stack_wagers(pot, collected, last_bets, last_stacks, bets, usable,
                                         value("hand.action_labels"))
            if trial is not None:
                bets, money_ok, recovered_from_stacks = trial, True, True
        closing_source = None
        if (desktop and self.panel_folds and not money_ok and None in bets
                and not money_conflict and collected == self.collected.get(street)):
            from .money137 import closing_wager228
            trial = closing_wager228(self.state, observation, hand, street, bets, stacks,
                                     seats, pot, collected, frozen)
            if trial is not None:
                closing_source = self.state.evidence
                bets, money_ok, recovered_from_stacks = trial, True, True
        if self.panel_folds and new_hand and money_ok and street=="preflop":
            from .money137 import waiting244
            self.waiting244 = waiting244(observation,dealer,self.ante,seats,bets,stacks,pot,collected)
        waiting = self.waiting244
        if waiting:
            labels = value("hand.action_labels")
            if (not isinstance(labels,(tuple,list)) or len(labels)!=9 or labels[waiting-1] is not None
                    or bets[waiting-1]!=0 or waiting in frozen or waiting in self.all_in217
                    or had_gap or street=="preflop" and collected!=8*self.ante):
                waiting = self.waiting244 = None
        if desktop and money_ok:
            from .money137 import crosscheck
            mismatch = crosscheck(self._confirmed137 or self.state,hand,street,proof_seats,bets,stacks,
                                  folded=frozen,waiting=waiting)
            if mismatch:
                money_ok = False
                money_conflict = mismatch
        if self.panel_folds and desktop and (base_changed or collected is None):
            money_ok = False
            # A partial display is a visibility gap. A complete contradictory
            # row is a conflict and cannot be quarantined as isolated noise.
            if base_changed and None not in bets:
                money_conflict = "street_collected_conflict"
        if money_ok:
            if self.panel_folds:
                from .money137 import record_folds
                record_folds(frozen, self.all_in217, observation, street, bets, stacks,
                             proof_seats, collected, pot, self.balanced.get(street))
                # A zero alone cannot retire a player. Require a balanced
                # same-street debit draining the previous positive stack.
                for seat in self.all_in217:
                    stack = stacks[seat-1]
                    if seat in frozen or seats[seat-1] is False or stack not in (0,None):
                        self.confirmed_all_in220.discard(seat)
                    elif stack == 0 and street in self.balanced and seats[seat-1] is True:
                        paid, prior = self.balanced[street]
                        old = prior[seat-1]
                        if type(old) is int and old > 0 and bets[seat-1] - paid[seat-1] == old:
                            self.confirmed_all_in220.add(seat)
            if collected is not None:
                self.collected[street] = collected
            self.balanced[street] = bets, stacks
            for seat, amount in enumerate(bets, 1):
                key = street, seat
                prior = self.street_wagers.get(key)
                if amount and seat not in by_seat and (prior is None or prior.amount != amount):
                    basis = ("reconciled_stack_and_pot" if recovered_from_stacks else
                             "reconciled_with_departed_seat" if recovered else "visible_reconciled")
                    entry = WagerEvidence(seat, street, amount, observation.frame_id, basis)
                    self.street_wagers[key] = entry
                    self.wager_evidence.append(entry)
        remaining = value("squid.remaining")
        owners = tuple(value(f"squid.seat.{index}") for index in range(1, 10))
        prior_squid = self.squid_evidence86
        self.squid_evidence86 = None
        if self.squid_evidence is not None:
            from .squid86 import COUNTERS
            if (money_ok and type(remaining) is int and 1 <= remaining <= 8
                    and observation.fields["squid.remaining"].reason in COUNTERS):
                audit = self.squid_evidence.update(observation, table, hand, ante=self.ante)
                self._hero_badge(observation, table, hand, audit, prior_squid, value)
                self._guard_badge_conflict(observation, audit, owners)
                self.squid_evidence86 = audit
                if audit["recoveries"]:
                    owners = audit["owners"]
            else:
                self.squid_evidence.clear()
                self.hero_evidence.clear()
        prior_state = self.state
        self.state = TableState(
            revision=self.state.revision+1, status="ok" if money_ok else "amount_unconfirmed",
            evidence=observation.frame_id, table_id=table, hand_id=hand, street=street,
            dealer=dealer, visible_cards=board, hero_cards=hero, pot=pot if money_ok else None,
            hand_start_kind=("opening" if opening_posted else "takeover") if new_hand and desktop else None,
            money_conflict=money_conflict if not money_ok else None,
            folded217=tuple(sorted(frozen)),
            all_in220=tuple(sorted(self.confirmed_all_in220)),
            prior_folds220=self._proof220,
            fold_source224=fold_source if money_ok else None,
            closing_source228=closing_source if money_ok else None,
            collected237=proof237 if money_ok else (),
            locked219=tuple(inherited),
            sources219=tuple((key,self._fixed219[key][1]) for key in inherited),
            hero_to_act=value("hero.to_act"),
            seats=seats, contributions=bets if money_ok else None,
            stacks=stacks,
            squid_remaining=remaining, squid_owners=owners,
            valid_until_ns=captured+self.ttl_ns,
            names=tuple(value(f"seat.{index}.name") for index in range(1, 10)),
            wager_evidence=tuple(self.wager_evidence), absent_contributions=departed,
        )
        self._proof220 = ()
        if desktop and self.game139=="classic-squid":
            self.eligibility140 = self._round140.observe(observation,self.state,self.squid_evidence86,self.ante)
            if self.eligibility140["status"]=="conflict":
                self.state = replace(self.state,status="squid_eligibility_conflict",hero_to_act=None,
                                     squid_owners=None,squid_remaining=None)
                self.squid_evidence.clear()
                self.hero_evidence.clear()
                self.squid_evidence86 = None
        if self.panel_folds and self.state.status=="ok":
            from .reveal208 import _valid_row, confirmed
            if not proof237 and _valid_row(observation,self.state) and confirmed((pot,collected,bets)):
                self._anchor237 = (self.state,self._scope219,collected)
            elif not proof237:
                self._anchor237 = None
            self._pot219 = pot
            fixed = {"dealer":dealer}
            fixed.update({f"board.{i}":c for i,c in enumerate(board,1)})
            fixed.update({f"hero.{i}":c for i,c in enumerate(hero or (),1)})
            for key,card in fixed.items():
                if key not in inherited:
                    self._fixed219[key]=(card,observation.frame_id)
        if desktop and money_ok:
            # A red card back is not a new stack. Keep any preceding
            # same-street budget solely as a veto, never as a returned value.
            prior = self._confirmed137
            self._confirmed137 = self.state
            if (prior and prior.status=="ok" and prior.hand_id==hand and prior.street==street
                    and prior.seats==seats and self.state.status=="ok"):
                blocked = {i for i in range(9) if stacks[i] is None and
                           getattr(observation.fields.get(f"seat.{i+1}.stack"),"reason",None)
                           =="stack_plate_red_occlusion"}
                if blocked:
                    self._confirmed137 = replace(self.state,
                        stacks=tuple(prior.stacks[i] if i in blocked else v for i,v in enumerate(stacks)),
                        contributions=tuple(prior.contributions[i] if i in blocked else v
                                            for i,v in enumerate(bets)))
        if desktop and self.panel_folds and not new_hand and not had_gap and money_ok and stacks[0] is None:
            from .opening242 import inherit_stack
            self.state = inherit_stack(prior_state,self.state,observation)
        return self.state
