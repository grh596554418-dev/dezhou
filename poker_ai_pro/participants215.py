"""Per-hand seat roles. Only the action route is allowed to affect the ledger."""
from .offline_review.ranges import RouteAction


SEATS = range(1, 10)


def decision_snapshot(state, positions, route, replay):
    """Attach round membership only when the applicable participation proof verifies."""
    row = snapshot(state, positions, route)
    if (replay.get("game") != "classic-squid" or replay.get("binding_error")
            or not row["dealt"] or "stacks" not in replay):
        return row
    from .participation86 import resolve
    current, audit = resolve(state, replay, row["dealt"], replay["blinds"][1])
    if current is not None and audit["status"] == "verified":
        if "dynamic164" in replay:
            row["round_players"] = sorted(current.round.players)
        elif audit.get("round_seats"):
            row["round_players"] = [f"seat:{i}" for i in audit["round_seats"]]
    return row


def snapshot(state, positions, route, *, round_packet=None):
    """Return one-based seat sets. Unknown players remain possible contenders.

    Actors are the players with chips, not the subset still owing a response.
    The round roster uses player tokens and can include departed participants.
    """
    dealt = set(positions) if len(positions) >= 2 else set()
    valid = bool(dealt) and all(a.seat in dealt and a.kind in
                               ("call", "raise", "bet", "fold", "check") for a in route)
    folded = set()
    for action in route:
        if not valid or action.seat in folded or (action.kind == "fold" and action.amount not in (None, 0)):
            valid = False
            folded.clear()
            break
        if action.kind == "fold":
            folded.add(action.seat)
    contenders = dealt - folded
    stacks = state.stacks or (None,) * 9
    seats = state.seats or (None,) * 9
    paid = state.contributions or (0,) * 9
    funded = {a.seat for a in route if a.kind in ("call","bet","raise") and (a.amount or 0)>0}
    statuses = []
    for i in SEATS:
        stack, occupied = stacks[i-1], seats[i-1]
        status = "unknown"
        if i not in dealt:
            if occupied is False:
                status = "empty"
            elif dealt and occupied is True:
                status = "not_dealt"
        elif i in folded:
            status = "folded"
        elif valid and type(stack) is int:
            if stack == 0 and (i in funded or (paid[i-1] or 0)>0):
                status = "all_in"
            elif stack > 0 and occupied is not False:
                status = "active"
        statuses.append(status)
    packet = round_packet or {}
    players = None
    if (packet.get("status") == "verified" and packet.get("hand_id") == state.hand_id
            and packet.get("frame_id") == state.evidence):
        players = sorted(packet["round"]["players"])
    return dict(hand_id=state.hand_id, dealt=sorted(dealt), contenders=sorted(contenders),
                actors=[i for i in SEATS if statuses[i-1]=="active"],
                folded=sorted(folded), all_in=[i for i in SEATS if statuses[i-1]=="all_in"],
                statuses=statuses, round_players=players,
                complete=valid and all(statuses[i-1]!="unknown" for i in dealt))


class DisplayState:
    """Lightweight direct evidence for non-decision frames. Never enters replay."""
    def __init__(self):
        self.key = None
        self.folded = set()
        self.all_in = set()

    def adopt(self, confirmed):
        """Prefer a complete READY ledger over tentative on-screen labels."""
        if (self.key is None or not confirmed.get("complete")
                or confirmed.get("hand_id") != self.key[-1]):
            return None
        self.folded = set(confirmed["folded"])
        self.all_in = set(confirmed["all_in"])
        return list(confirmed["statuses"])

    def update(self, state, positions, observation):
        if not state.hand_id or state.evidence != observation.frame_id or observation.status != "ok":
            return ["unknown"] * 9
        key = observation.source_id, state.table_id, state.hand_id
        if self.key != key:
            self.__init__()
            self.key = key
        labels = observation.fields.get("hand.action_labels")
        if labels and labels.confidence >= .78 and labels.value and len(labels.value) == 9:
            self.folded.update(i for i in SEATS if labels.value[i-1] == "fold" and i not in self.all_in)
        route = [RouteAction(state.street, i, "fold") for i in self.folded if i in positions]
        row = snapshot(state, positions, route)
        self.all_in.update(row["all_in"])
        for i in self.all_in:
            if i in row["dealt"]:
                row["statuses"][i-1] = "all_in"
        return row["statuses"]
