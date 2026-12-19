"""Re-run the supplied DEMO inputs in the versioned G54 range and EV pipeline."""
import argparse
import json
from pathlib import Path

from poker_ai_pro.g54.p1_engine import DecisionEngine
from poker_ai_pro.g54.p1_rules import derive_limits
from poker_ai_pro.g54.state import TableState


class DemoLookup:
    def __init__(self, strategy):
        self.strategy = strategy

    def for_decision(self, bound, legal, **_):
        return self.strategy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new log file")
    cases = json.loads(args.fixture.read_text(encoding="utf-8"))
    for case in cases:
        native = case["state"]
        replay, strategy = case["replay"], case["strategy"]
        if replay.get("data_class") != "DEMO" or strategy.get("source_type") != "DEMO":
            raise ValueError("This runner accepts DEMO fixtures only")
        for key in ("visible_cards", "hero_cards", "seats", "stacks", "contributions", "squid_owners"):
            if native.get(key) is not None:
                native[key] = tuple(native[key])
        result = DecisionEngine(args.out, strategy_lookup=DemoLookup(strategy), strategy_mode="DEMO").evaluate(
            TableState(**native), replay=replay, limits=derive_limits)
        if result.get("ev_status") != "COMPLETE" or result["selected_action"] is not None:
            raise ValueError(result.get("failure_reason"))
        values = result["ev"]["actions"]
        for row in values.values():
            if ("squid_ev_fraction" in row) != (case["game"] == "classic_squid"):
                raise ValueError("Unexpected squid EV field")
        print(case["game"], replay["comparison_case"], {key: round(row["ev"], 5) for key,row in values.items()})


if __name__ == "__main__":
    main()
