"""Retry a clipped compact wager only on an unresolved decision frame."""
from .calibration import H5_831
from .h5_831 import COMPACT_WAGERS, crop, gold_digits, reconcile_wagers
from .observation import Field
from .replay_evidence import (_wager_candidates, compact_wager_options,
                              compressed_wager_mask, match_digits)


KEYS = tuple(f"seat.{s}.bet" for s in range(1,10))


def eligible(layout, geometry, fields):
    def read(key):
        item = fields.get(key)
        if item and .78<=item.confidence<=1 and "conflict" not in item.reason:
            return item.value
    total, base = read("pot.total"), read("pot.collected")
    return (layout==H5_831 and geometry=="compact" and read("hero.to_act") is True
            and read("hand.settlement_banner") is False
            and type(total) is int and type(base) is int and total>base>=0
            and all(key in fields and fields[key].value is None
                    and "conflict" not in fields[key].reason for key in KEYS))


def retry(frame, layout, geometry, fields):
    if not eligible(layout,geometry,fields):
        return
    rows = []
    extensions = {}
    for index, rect in enumerate(COMPACT_WAGERS):
        region = crop(frame,rect)
        options = _wager_candidates(region,True)
        if not options:
            return
        rows.append(options)
        if len(options)!=1 or 0 in options:
            continue
        short = next(iter(options))
        longer = match_digits(gold_digits(region))
        if not longer or longer<=short or not str(longer).startswith(str(short)):
            continue
        if all(compact_wager_options(compressed_wager_mask(region,threshold=t))=={longer}
               for t in (152,156,160,164)):
            extensions[index] = longer
            rows[index] = options | {longer}
    if not extensions:
        return
    amounts = reconcile_wagers(fields["pot.total"].value,fields["pot.collected"].value,rows)
    if amounts is None or any(amounts[i]!=n for i,n in extensions.items()):
        return
    for key,amount,rect in zip(KEYS,amounts,COMPACT_WAGERS):
        fields[key] = Field(amount,.89,rect,"complete_wager_digits_reconciled240")
