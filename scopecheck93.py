"""Exercise real incomplete clips and isolated simulated receipts. Never open live databases."""
import argparse
import json
from pathlib import Path

import archivecheck82
from tests.test_scope93 import trial


def run(project):
    clips = archivecheck82.run(project)
    outcomes = {}
    for case in ("hidden", "room", "glyph", "gap", "lobby", "lineup", "duplicate", "tamper"):
        row = outcomes[case] = trial(case)
        counts, results = row["counts"], row["outcomes"]
        if case in ("hidden", "duplicate"):
            ok = (counts["hands"] == 1 and counts["roster"] == 9 and counts["events"] > 0
                  and not counts["preflop_opportunities"] and results[0]["inserted"] == 1)
            if case == "duplicate":
                ok = ok and len(results) == 4 and all(r["inserted"] == 0 and r["skipped"] == 1 for r in results[1:])
        elif case == "tamper":
            ok = results[0].get("rejected") and not any(counts.values())
        else:
            ok = not any(counts.values()) and row["reasons"][0][0].startswith("capture93_")
        if not ok:
            raise RuntimeError(f"Unexpected {case} result {row}")
    return dict(version=93, real_incomplete_clips=clips,
                scope="Synthetic table evidence with real MP4 sealing, replay, settlement and SQLite import.",
                simulated=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    source, target = args.project.resolve(), args.report.resolve()
    if target.suffix.lower() != ".json" or source in target.parents:
        parser.error("Choose an independent JSON output outside the source project.")
    report = run(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("Real clip checks", len(report["real_incomplete_clips"]["tests"]), "simulated", len(report["simulated"]))
