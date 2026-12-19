# v20 offline Solver replay

Run `python -X utf8 -m unittest discover -s tests` with POKER_TEST_TK=1
to exercise the synthetic preflop and river fixtures, unknown EV, tree mismatch,
namespace separation, and payload integrity.

Use verify_g54_replay.py with the usual original recording and decision frame.
Pass --offline-solver MANIFEST --solver-tree TREE --solver-manifest-sha256 DIGEST.
DIGEST must come from the review of the authorization, Solver configuration and
published result. The tree is an independently chosen offline analysis input.
Pass --show-offline to hold the resulting analysis tab open and
--offline-approximate to include the existing database-driven preflop comparison.
The solver export uses chip amounts; match the action amount convention from
the recorded legal action specification. A missing combo EV stays unknown.

If the replay lacks sourced settlement fields, optionally pass a reviewed JSON
using --solver-reviewed-rules. It must specify game, blinds, ante and provenance,
and may supply rake_percent, rake_cap, squid_rules and settlement_sha256.
Conflicts with observed rules are rejected. A chip-only result does not represent
complete classic-squid utility.

Real solve requests are under poker_ai_pro_reports. Both are requests for input,
not Solver export or recommendation.
