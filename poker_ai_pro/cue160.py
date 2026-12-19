"""Supplemental pot caption for encoded compact H5 replays only."""
import base64
import zlib

import numpy as np

from .calibration import H5_831, H5_ENCODED_SIZE

# 20261211_002515_c52b363a / frame 391, detail(gray_crop(TERMINAL["compact"])).
# Only the 58x16 caption is retained, without player or payout pixels.
COMPACT_POT = np.frombuffer(zlib.decompress(base64.b64decode(
    b"eNqdU2t3gyAMvaidLSqiBbQ+js/ubP//Dy6A7XY2/bBGJYEk3NyAgJeAPuasCEcSPAcvzAtZ2dUO/ber27SZ"
    b"Y6ua6HA/E5LbTc/vTddcTVGaZiBXUuMG1EfFSDVOpvvUCdmnR1R+3gzKTKmKn8V6SFLzyZutxVSQvdFdZteY"
    b"rbKitxYj28NsN23heGlDkbgF/jESi1o1Ln9HxhQsCJFTXUgVbLvE5uJcd27W7vMsZW0K3VogrlEZKfuqGErv"
    b"VRTg2P6SR/ly03RAmprBtjRoeqBjPu1CskuClBiVlC4Kv73yvmuBKkAV890TnSAyIPTNNW8WREKEtCOi5clw"
    b"p0WqR5Zbo4wkxwwMrRIyvGFg6Am/u7gbcv/Lk5ie5n6Z5tWeBoWOVFmOeGn9vZL3eV2HRRx16P/ySiZjryTT"
    b"z/UFBkIQmw=="
)), dtype=np.uint8).reshape(16, 58)


def encoded_compact(layout, size, geometry, frame_id, source_id):
    return (layout == H5_831 and size == H5_ENCODED_SIZE and geometry == "compact"
            and str(frame_id).startswith("live:") and str(source_id).lower().endswith(".mp4"))
