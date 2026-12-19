"""Recheck disputed H5 amounts before accepting a unique whole-table balance."""

from . import h5_831 as h5
from . import replay_evidence as evidence
from .h5_stacks import plate_value
from .observation import Field

KEYS = ("pot.total", "pot.collected", *(f"seat.{seat}.bet" for seat in range(1, 10)))


def balanced(proposal):
    """Never infer a missing digit merely by subtracting the other amounts."""
    if not isinstance(proposal, (tuple, list)) or len(proposal) != 3:
        return {}
    total, collected, wagers = proposal
    if not isinstance(wagers, (tuple, list)) or len(wagers) != 9:
        return {}
    values = (total, collected, *wagers)
    if any(type(v) is not int or v < 0 for v in values) or total != collected + sum(wagers):
        return {}
    return dict(zip(KEYS, values))


def _pot_support(frame, geometry, key, current, proposed, values, fields):
    # A confirmed amount, even in seat 1's absence, always vetoes a different proposal.
    if (current.reason not in ("visible_numeric_display", "unresolved_original_ocr")
            or current.confidence >= .88):
        return False
    other = KEYS[1] if key == KEYS[0] else KEYS[0]
    if fields[other].value != values[other] or fields[other].confidence < .78:
        return False
    rectangles = (h5.COMPACT_TOTAL, h5.COMPACT_BASE) if geometry == "compact" else (h5.TOTAL, h5.BASE)
    region = h5.crop(frame, rectangles[KEYS.index(key)])
    plate = plate_value(region)
    if plate != proposed:
        if plate is None and key == "pot.total" and geometry == "compact":
            from .pot91 import confirm_total
            return confirm_total(frame, proposed, current.value)
        return False
    if h5.white_number_supports(region, proposed):
        return True
    # The white mask can truncate a dim label. Require matching displays and
    # no wagers, plus multiple thresholds reading the longer number on its plate.
    return (values[other] == proposed and proposed != current.value
            and str(proposed).startswith(str(current.value))
            and h5.white_number_supports(h5.crop(frame, rectangles[KEYS.index(other)]), proposed))


def _wager_support(frame, geometry, key, previous, proposed):
    if not proposed:
        return False
    rects = h5.COMPACT_WAGERS if geometry == "compact" else h5.WAGERS
    mask = evidence.compressed_wager_mask(h5.crop(frame, rects[int(key.split(".")[1]) - 1]))
    if not mask.any():
        return False
    options = evidence.compact_wager_options(mask) if geometry == "compact" else set()
    options.add(evidence.match_digits(mask, full=geometry == "full", compact=geometry == "compact"))
    return proposed in options and previous not in options


def supplement(frame, geometry, fields, proposal):
    """Commit the entire group together, keeping raw contested evidence for audit."""
    rechecked = proposal is None
    if rechecked:
        from .wager91 import recover
        proposal = recover(frame, geometry, fields)
    values = balanced(proposal)
    if not values:
        from .pot91 import withhold_conflict
        return withhold_conflict(frame, geometry, fields)
    disputes = {}
    for key, amount in values.items():
        current = fields[key]
        if current.value is not None and current.value != amount:
            ok = (key in KEYS[:2] and _pot_support(frame, geometry, key, current, amount, values, fields))
            disputes[key] = (current, ok)
        if key in KEYS[:2] and current.value is None:
            original = fields.get(key + "_candidate")
            if original and original.value is not None and original.value != amount:
                disputes[key + "_candidate"] = (
                    original, _pot_support(frame, geometry, key, original, amount, values, fields))
        if key in KEYS[2:]:
            original = fields.get(key + "_candidate")
            if original and original.value is not None and original.value != amount:
                ok = (original.reason == "unreconciled_visible_digits"
                      and _wager_support(frame, geometry, key, original.value, amount))
                disputes[key + "_candidate"] = (original, ok)
    veto = any(not ok for _, ok in disputes.values())
    for key, (original, ok) in disputes.items():
        amount = values[key.removesuffix("_candidate")]
        fields["money85.original." + key] = original
        fields["money85.proposal." + key] = Field(
            amount, 0., original.roi, "glyph_and_balance_support" if ok else "unresolved_digit_conflict")
    if veto:
        from .pot91 import withhold_conflict
        return withhold_conflict(frame, geometry, fields)
    for key, amount in values.items():
        current = fields[key]
        if current.value is None or current.value != amount or current.confidence < .78:
            fields[key] = Field(amount, .88, current.roi,
                                "multi_mask_wagers_reconciled" if rechecked else "encoded_digits_reconciled")
    return fields

