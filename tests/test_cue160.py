import base64
import unittest
import zlib

import numpy as np

from poker_ai_pro.cue160 import COMPACT_POT, encoded_compact
from poker_ai_pro.replay_cues import cue_templates, score_template


def patch(data):
    return np.frombuffer(zlib.decompress(base64.b64decode(data)), np.uint8).reshape(16, 58)


# Frame 2944 during payout and frame 388 with a numeric pot.
PAYOUT = patch(
    b"eNqlU2t3gjAMvS3gg8daoBWEilZx7uz//8CltEyP6Ied5UNIk9zePCjwLBHeyXOEOeGcrFSRKsw91IX83XHt"
    b"rEP8ALqbTmnCe+DmszNdva9L3Q6Uv+3QMlTvipHKnuv+W2dkJ21wVlkwDlQTVcHvRJ7WOU6+mKh3nArS6NqI"
    b"lfMkpEqg7cRh81jjbPTBdnSZwo4++eTY3o4UbXXj+1mKLdwNXOzdsLQjQRFCaaqpfxFmtpBSib2udJ97pG6U"
    b"7Jt6CHNRHsmeUbOjDN+cquU+fxK6iJaTxPYVpeCbDMVA45R0kFOfXgF1iYajTrcvfxOLrJiGzAhNhERXIeUo"
    b"IyR23jPaJVAPyOW01kjmuAJHo4SMewcxNBjj9oPVdYmkTuPxZEc70mHdITpHru3kRhUYCoqv0/Vixw/8Q9hf"
    b"UpLHd8J+X8r8YN7h2IuBUvoP/nkQsA=="
)
PLAYING = patch(
    b"eNqVUg1PglAUPZCbH0vddFlbpcwSkgAHEpACazFpwI/o//+L7nsPlRnQuhu888579+u8C3CT6JNxYWdCQqNJ"
    b"5Vmny5fZ3eDo2usfHYeVIJVQAk6+HPrf556bu4LvFX55+Haoz8zYYeIHzwQTit7/tji/8U1xQfPt+rIZpTxh"
    b"vQT09Zk+YCAiKDpcfq2pZXtFZfVwq474Vrcw8xgYZ0BE61WjUjHzVDXDTAParT6BJW84GwNJVcpfFpGnt2Go"
    b"mAJ7WhesPesGImezRaRQ+MilWcCkRHjQqEme12r1jFWRF3hVkIbBznAco2tnzt5+cbZ6rbqC+SBd5yFD+UTw"
    b"c/2kntyWs2B1RcFoGsYlY7yXoJO2jCCw0/jtMDq9qbYtwXUk/zHCTRPWNvqXtCyJ12uc18rjSv8o5gdevBvZ"
)


class CompactCaption160(unittest.TestCase):
    def test_replay_only(self):
        args = ["h5-831", (834, 1478), "compact", "live:2944", "video.mp4"]
        self.assertTrue(encoded_compact(*args))
        for i, other in enumerate(["legacy-h5-compact", (831, 1475), "full", "desktop-still:1", "screen"]):
            with self.subTest(field=i):
                self.assertFalse(encoded_compact(*args[:i], other, *args[i+1:]))

    def test_payout_only(self):
        self.assertLess(score_template(PAYOUT, cue_templates()["settlement_compact"]), .88)
        self.assertGreaterEqual(score_template(PAYOUT, COMPACT_POT), .88)
        self.assertLess(score_template(PLAYING, COMPACT_POT), .88)
