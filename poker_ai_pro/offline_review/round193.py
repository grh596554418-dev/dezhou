"""Do not combine marks carried from the preceding round with a fresh counter."""
from .display187 import COUNTER
from .jumps203 import check_overlay


def retire_changed_round(history, readings):
    check_overlay(history, readings)
    counter = readings["table"]["squid.remaining"]
    if counter.get("status") != "known" or type(counter.get("value")) is not int:
        return
    last = history.saved.get(COUNTER)
    if last is None or not last.text or last.text == f"剩余鱿鱼 {counter['value']}":
        return
    for row in readings["seats"]:
        key = (row["seat"], "squid")
        if row["squid"].get("status") != "known":
            history.discard(key)

