"""Desktop fixed facts. Reuse is explicit; raw Field values are never patched."""


def reuse(tracker, observation, read, table_key):
    old = tracker.context
    fixed = tracker._fixed219
    if not fixed or old is None or old.table != table_key or tracker.settled_table is not None:
        return {}
    dealer = read("dealer")
    board = tuple(read(f"board.{i}") for i in range(1,6))
    total = read("pot.total")
    pending = tracker.pending
    if (dealer not in (None,old.dealer) or any(c is False for c in board[:len(old.board)])
            or pending and (pending[1]!=old.dealer or len(pending[2])<len(old.board))
            or type(total) is int and tracker._pot219 is not None and total<tracker._pot219):
        fixed.clear()
        return {}
    # Explicitly removed cards cannot seed a later occluded frame. A fresh
    # complete direct read may re-establish the hole cards in the same hand.
    if read("hero.card_backs") is True or any(read(f"hero.{i}") is False for i in (1,2)):
        fixed.pop("hero.1",None)
        fixed.pop("hero.2",None)
    result = {}
    for key, (expected, frame) in fixed.items():
        raw = observation.fields.get(key)
        if (raw and (raw.value not in (None,expected)
                     or any(word in (raw.reason or "") for word in ("conflict","duplicate")))):
            fixed.clear()
            return {}
        if read(key) is None:
            result[key] = expected
    return result
