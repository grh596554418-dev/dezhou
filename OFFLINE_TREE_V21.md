# v21 conditional offline betting tree

In the production project, use verify_g54_replay.py with the existing video,
start, decision frame and recording timezone, then add --offline-tree
--samples 2400 --tree-max-raises 3 --out NEW_DIRECTORY. Use --show-offline
to keep the analysis tab open. The same entry can also display a separately
verified offline Solver baseline. Run with --tree-max-raises 0 to quantify the
effect of moving modeled opponent raises into calls. The forced Hero candidate
is still evaluated and can itself be an increase.

The street engine continues in the verified seat order until action closes.
It carries unmatched wagers, cumulative short all-in reopening, refunds and
side pots. Earlier streets use a checkdown rollout after the modeled street.
Rake rounding, postflop reaction probabilities, future-play rules and equal
squid payer chances are conditional assumptions. Postflop seat profiles can
condition range weights from the historical opportunities and verified shows.
Postflop reaction probabilities do not yet have a matched population model.
Numbers of adopted opportunities and time cutoff are recorded alongside
physical range weights and the decision prefix.

Validation cases: original 20261202_003914 video, frames 1400–1664, true
five-player classic squid; normalized synthetic ordinary river, with checked
street prefixes; deterministic four-seat reraised side-pot and three-seat
short-all-in non-reopen/refund. Original history hand 1129 shows a river at
frame 725 but the panel does not confirm it is Hero's turn there.
