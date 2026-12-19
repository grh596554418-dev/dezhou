"""Incremental observation of provable chip movements from replay state."""

from .ranges import RouteAction


class ObservedRoute:
    def __init__(self):
        self.hand = None
        self.table = None
        self.previous = None
        self.display = None
        self.actions = []
        self.gaps = set()

    def update(self, observation, state):
        if observation.status != "ok":
            self.__init__()
            return
        table = observation.fields.get("table_id")
        if table and table.value is not None and table.confidence >= .78 and self.table != table.value:
            self.__init__()
            self.table = table.value
        if state.hand_id is None:
            return
        if state.hand_id != self.hand:
            current_table = self.table
            self.__init__()
            self.table = current_table
            self.hand = state.hand_id
            self.unknown(state, "start of clip or initial blind/action order unknown")
        old, self.previous = self.previous, state
        total = self.number(observation, "pot.total")
        collected = self.number(observation, "pot.collected")
        earlier_display = self.display
        self.display = (state.street, total, collected, state.stacks, state.evidence)
        if state.contributions is None or state.pot is None:
            inferred = self.first_wager_from_display(earlier_display, self.display)
            if inferred is not None:
                self.actions.append(inferred)
            self.unknown(state, "wager amounts unavailable")
            return
        if old is None or old.street != state.street:
            if old is not None:
                self.unknown(state, "street transition; checks or actions between reads unknown")
            return
        if old.contributions is None or old.pot is None:
            self.unknown(state, "movement during unreadable frames")
            return
        changes = [(i, after-before) for i, (before, after) in
                   enumerate(zip(old.contributions, state.contributions), 1) if after != before]
        if not changes:
            return
        seat, amount = changes[0]
        if (len(changes) != 1 or amount <= 0 or state.pot-old.pot != amount
                or old.seats and old.seats[seat-1] is False):
            self.unknown(state, "simultaneous movements, refund or unreconciled change")
            return
        high = max(old.contributions)
        kind = "bet" if not high else "raise" if state.contributions[seat-1] > high else "call"
        self.actions.append(RouteAction(state.street, seat, kind, amount, old.pot, state.evidence))

    def unknown(self, state, reason):
        key = state.street, reason
        if key not in self.gaps:
            self.gaps.add(key)
            self.actions.append(RouteAction(state.street, None, "unknown", evidence=f"{state.evidence} · {reason}"))

    @staticmethod
    def number(observation, key):
        field = observation.fields.get(key)
        return field.value if field and type(field.value) is int and field.confidence >= .78 else None

    @staticmethod
    def first_wager_from_display(before, after):
        if before is None:
            return None
        street, pot, collected, old_stacks, frame = before
        current, new_pot, new_collected, stacks, new_frame = after
        if (street != current or street == "preflop" or pot is None or new_pot is None
                or pot != collected or collected != new_collected or new_pot <= pot or not stacks or not old_stacks):
            return None
        changes = [(seat, old-new) for seat, (old, new) in enumerate(zip(old_stacks, stacks), 1)
                   if old is not None and new is not None]
        changed = [(seat, delta) for seat, delta in changes if delta]
        if len(changes) >= 3 and len(changed) == 1 and changed[0][1] == new_pot-pot:
            seat, amount = changed[0]
            return RouteAction(street, seat, "bet", amount, pot, f"{frame} → {new_frame} · stack/pot reconciled")
        return None
