"""Read-only checks for the archived 16:53 incident and the capture clock."""
from hashlib import sha256
from pathlib import Path
import json

DIGEST = 'dde87a0d09860728d37e87b1e7c296431eb580e420af24ae6c213eba3e073b8e'
CASES = {5255: (150, 27), 5730: (69, 69), 5809: (522, 69), 6092: (4207, 729)}


def windows(rows):
    for frame, pair in CASES.items():
        r = rows[frame]
        pot = r['latency80']['integrity87']['pot']
        if (r['frame'] != frame or r['recorded_frame'] != frame
                or (pot['total'], pot['collected']) != pair):
            raise ValueError(f'Incorrect anchor {frame}')
    gaps = []
    for start, stop, kind in ((5715, 5865, 'street'), (6056, 6096, 'wager')):
        for r in rows[start:stop+1]:
            layer = r['latency80']
            p = layer['integrity87']['pot']
            if kind == 'street':
                valid = (not r['hand'] and not r['street']
                         and layer['capture84']['fast90']['board_count'] == 3)
            else:
                valid = (p['total'] == 4207 and p['visible_wagers'] == [None]*9)
            if not valid:
                raise ValueError(f'Changed evidence {r["frame"]}')
        duration = rows[stop]['latency80']['capture_ns'] - rows[start]['latency80']['capture_ns']
        gaps.append((kind, stop-start+1, round(duration/1e9, 3)))
    return gaps


def audit(folder):
    folder = Path(folder)
    if sha256((folder/'video.mp4').read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Recording mismatch')
    rows = [json.loads(line) for line in (folder/'latency80.jsonl').read_bytes().splitlines()]
    with (folder/'frames.jsonl').open(encoding='utf8') as fp:
        stamps = [json.loads(line)[0] for line in fp]
    if len(rows) != 6466 or stamps != [r['latency80']['capture_ns'] for r in rows]:
        raise ValueError('Capture clock mismatch')
    return windows(rows)


if __name__ == '__main__':
    import sys
    print(audit(sys.argv[1]))

