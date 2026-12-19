"""Validate the versioned baseline for the 3/6 table."""

import json
from pathlib import Path


DEFAULT_RULES = Path(__file__).parent / "cash_3_6.json"
BASELINE = {
    "version": 1, "table_type": "cash", "seats": 9,
    "small_blind": 3, "big_blind": 6, "ante": 3, "ante_scope": "dealt_players",
}
RAKE_BASELINE = {"rate_bps": 300, "hand_cap": 18}
RAKE_POLICIES = {
    "eligibility": {"unknown", "always", "flop_seen"},
    "basis": {"unknown", "eligible_contested"},
    "rounding": {"unknown", "floor", "nearest", "ceil"},
    "allocation": {"unknown", "main_first", "proportional"},
}
EXTRAS = ("odd_chip_policy", "insurance_policy", "special_reward_policy")
SQUID_POLICIES = ("initial_count", "reward", "penalty", "allocation", "trigger", "reset")
SQUID_MARKERS = {"holder_marker": "pink_avatar_top_right",
                 "remaining_counter": "table_top_left_number"}


def validate_rules(config):
    keys = set(BASELINE) | set(EXTRAS) | {"rake", "classic_squid"}
    if not isinstance(config, dict) or config.keys() != keys:
        raise ValueError("Unexpected or missing v1 rule fields.")
    for key, expected in BASELINE.items():
        if type(config[key]) is not type(expected) or config[key] != expected:
            raise ValueError(f"{key} must be {expected!r} for the 3/6 baseline.")
    rake = config["rake"]
    if not isinstance(rake, dict) or rake.keys() != RAKE_BASELINE.keys() | RAKE_POLICIES.keys():
        raise ValueError("Unexpected or missing rake fields.")
    for key, expected in RAKE_BASELINE.items():
        if type(rake[key]) is not int or rake[key] != expected:
            raise ValueError(f"rake.{key} must be {expected}.")
    for key, allowed in RAKE_POLICIES.items():
        if not isinstance(rake[key], str) or rake[key] not in allowed:
            raise ValueError(f"Invalid rake.{key}.")
    squid = config["classic_squid"]
    if not isinstance(squid, dict) or squid.keys() != SQUID_MARKERS.keys() | set(SQUID_POLICIES):
        raise ValueError("Unexpected or missing classic squid fields.")
    for key, expected in SQUID_MARKERS.items():
        if squid[key] != expected:
            raise ValueError(f"Invalid classic_squid.{key}.")
    for path, value in [(k, config[k]) for k in EXTRAS] + [
        (f"classic_squid.{k}", squid[k]) for k in SQUID_POLICIES
    ]:
        if value is not None and value != "unknown":
            raise ValueError(f"{path} is reserved for unknown policy in stage 0.")
    return config


def load_rules(path: Path = DEFAULT_RULES):
    return validate_rules(json.loads(path.read_text(encoding="utf-8-sig")))
