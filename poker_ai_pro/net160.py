"""Additional compact yellow net glyphs. No change to receipt or ledger checks."""
from functools import lru_cache

import cv2
import numpy as np

# Binary glyph masks manually labelled from compact recordings. Include 5,
# missing in the original net alphabet. Format: height, width, packed bits.
_SAMPLES = {
    '+': (
        (8, 8, '101818ffff181818'),
        (8, 8, '080818ff7f080808'),
        (8, 8, '101018ffff181818'),
        (8, 8, '101010feff101010'),
        (8, 8, '101010ff3e101010'),
        (9, 8, '101010ffff10101010'),
        (8, 8, '081818ffff181818'),
        (9, 9, '0804020ffff84020100800'),
        (8, 8, '181818ffff181818'),
        (8, 8, '101010ff7e101010'),
        (8, 8, '101818ffff181010'),
        (8, 8, '080818ff3e181808'),
    ),
    '0': (
        (13, 9, '1c3f38d86c160f0783c1e098cfc3c0'),
        (13, 9, '1c1f98cc3c1e0f0783c1e0d8c7e1c0'),
        (13, 9, '1c3f38d86c160f0783c16098cfc3c0'),
        (13, 8, '3c7ec3c3c3c3c3c3c3c3c37e3c'),
    ),
    '1': (
        (12, 5, '11ff318c6318c630'),
        (12, 5, '11fe318c6318c630'),
        (12, 5, '33be73984638c420'),
        (12, 4, '17f333333333'),
        (12, 5, '33be739cc318cc20'),
        (12, 5, '19fe318c6318c630'),
    ),
    '2': (
        (13, 8, '3c7ec3c303060e1c3060e0fffe'),
        (13, 9, '1c1f98d834301818183838181fe7f0'),
        (13, 8, '3c7ec3c383070e1c30e0c0ffe0'),
        (13, 8, '3c7ec3c383070e1c3060e0ffff'),
        (13, 8, '387ec78383070e1c3060c0fffe'),
        (13, 9, '1c1f98d834301818183818181fe7f0'),
    ),
    '3': (
        (13, 8, '3c7ec383030e1e070383c7fe7c'),
        (13, 9, '3e3f9840203078380201e0f8cfe1c0'),
        (13, 8, '3c7ec3c3030e1e030383c3fe3c'),
        (13, 8, '3c7ec383030e1e030383c3fe7c'),
        (13, 9, '3e3fb0c86030703c0601e0f8cfe3c0'),
        (13, 9, '3e3fb0402030703c0601e0f8cfe1e0'),
        (13, 8, '1c7ec3c3030e1e030181c37f3c'),
    ),
    '4': (
        (12, 10, '0301c0703c190c42118cff9ff01004'),
        (12, 9, '020383c36131198d86ffffc0c060'),
    ),
    '5': (
        (13, 9, '7f3fb0180dc7f90c0301e0f8cfc1c0'),
        (13, 8, 'feffc080d8fe87030383c7fe38'),
    ),
    '6': (
        (13, 9, '1e3f90d80c07f38d83c1e0d8cfc1c0'),
        (13, 9, '1e1f986c0c07fb87c3e1b0d867e1e0'),
        (13, 8, '3c7ec3c0c0fee7c3c3c3c37e3c'),
        (13, 9, '1c3f98d80c07fb8d82c1e0f8cfe3c0'),
        (13, 9, '1e1f986c0e07fb87c3e0b0d867e1e0'),
    ),
    '7': (
        (13, 9, '7f7fc0c060303018180c0606030100'),
        (13, 8, 'feff030206040c0c1818383020'),
        (13, 8, 'ffff03030606040c0c18183010'),
        (13, 8, 'feff060606040c081818303020'),
        (12, 8, 'ffff0306060c0c0818183030'),
    ),
    '8': (
        (13, 9, '3c3f30d86c33f9fd86c1e0f0efe3c0'),
        (13, 9, '1e3f9868361bf9fcc3c1e0d86fe1c0'),
        (13, 9, '1c3f986c361bf9fcc3c1e0786fe3e0'),
    ),
    '9': (
        (13, 9, '1c3f987c3c1b0d8e7f01a0d8cfe1e0'),
        (13, 9, '1c3f98c83c1a0d8e7f01a0d8cfe3c0'),
        (13, 9, '1e1f986c3c1b0dce7f0180d8cfe1e0'),
        (13, 8, '3c7ec3c3c1c3e77f0101c27e3c'),
    ),
}


def _feature(mask):
    return cv2.resize(mask.astype(np.float32), (14, 20), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def _bank():
    result = {}
    for key, values in _SAMPLES.items():
        result[key] = np.stack([
            _feature(np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8))[:h*w].reshape(h, w))
            for h, w, bits in values
        ])
    return result


def _digit(glyph, sign):
    h, w = glyph.shape
    if sign:
        if not (6 <= h <= 10 and 6 <= w <= 10):
            return None
    elif not (11 <= h <= 14 and 4 <= w <= 10):
        return None
    feature = _feature(glyph)
    scores = sorted((float(np.abs(samples-feature).mean(axis=(1, 2)).min()), key)
                    for key, samples in _bank().items())
    score, label = scores[0]
    if score > .145 or scores[1][0]-score < .055 or (label == "+") != sign:
        return None
    return label


def _read(mask):
    cols = mask.any(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, cols, False]))
    if len(edges) not in (4, 6, 8, 10, 12) or abs(edges[0]+edges[-1]-72) > 7:
        return None
    labels = []
    prev = None
    for left, right in edges.reshape(-1, 2):
        strip = mask[:, left:right]
        rows = np.flatnonzero(strip.any(axis=1))
        center = (left+right)/2
        if prev is not None and not 6 <= center-prev <= 13:
            return None
        prev = center
        if not 14 <= rows[-1] <= 19:
            return None
        label = _digit(strip[rows[0]:rows[-1]+1], not labels)
        if label is None:
            return None
        labels.append(label)
    if labels[1] == "0":
        return None
    return int("".join(labels[1:]))


def compact_net(frame, x, y):
    b, g, r = cv2.split(frame[y-29:y-8, x-36:x+36].astype(np.int16))
    yellow = (g > b+15) & (r > b+25)
    if np.count_nonzero(yellow & (r > 130)) < 30:
        return None
    results = [_read(yellow & (r > threshold)) for threshold in (120, 130, 140)]
    valid = [value for value in results if value is not None]
    return valid[0] if len(valid) >= 2 and len(set(valid)) == 1 else None
