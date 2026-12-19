"""Reproduce the v60 corrections and bind the audited v47 replay prefixes."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
import sys

from replay60 import paths
from poker_ai_pro.retrieval58 import _hash, _validated

REPORTS = Path(__file__).resolve().parent / 'poker_ai_pro_reports'
COUNTERS = '777158d2cb6d3760d4005a583dc087ba5b8c219f2270b47f266cb44188a66ddd'
SOURCES = {
    'a': ('21330e1a24cbe7011a175a1a17f959eb8a2ca054c0b37b7243fd3b24c6764b4e',
          '7543d35af55251100122a44231739cccc977f0672b7003e1f64782fa9b5fdf15'),
    'b': ('252a80d6de5eeb0977c875307ac8e12adf6f73d3ee893a8a9366b2b76fc34c43',
          'c675e2385a34ddd68c5e413bf664ce093f927ec25190f7eef8445bd045e7886e'),
}


def checked(file, digest):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'Source mismatch {file}')
    return raw


def iter_corrected(root):
    if not __debug__:
        raise RuntimeError('Source checks require assertions enabled')
    for batch in json.loads(checked(REPORTS/'counters60.json', COUNTERS)):
        label = batch['label']
        folder, = (Path(root)/'poker_ai_pro_reports').glob('*v47_final_'+label)
        for name, digest in zip(('frames.jsonl', 'panel.p2g54.jsonl'), SOURCES[label]):
            checked(folder/name, digest)
        _, meta, logs = paths(Path(root), label)
        assert sorted(logs) == sorted(x['frame'] for x in batch['items'])
        for x in batch['items']:
            i = x['frame']
            r = deepcopy(logs[i])
            s = r['input_snapshot']['state']
            rep = r['input_snapshot']['replay']
            assert x['actual'] == x['expected'] and x['confidence'] >= .78
            assert x['same_hand'] and meta[i]['hand'] == s['hand_id'] == rep['hand_id']
            if x['seat1'] is not None:
                origin = int(x['evidence'].rsplit(':', 1)[1])
                assert origin < i and meta[origin]['hand'] == meta[i]['hand']
                assert 0 < meta[i]['capture_ns'] - meta[origin]['capture_ns'] <= 12_000_000_000
            s['squid_remaining'] = x['actual']
            s['squid_owners'][0] = x['seat1']
            rep['observed_squid'] = dict(remaining=x['actual'], ownership=s['squid_owners'])
            yield label, i, r


def build(root):
    rows = []
    for label, frame, r in iter_corrected(root):
        replay = r['input_snapshot']['replay']
        try:
            b, _, _, key = _validated(r)
        except ValueError:
            if (label, frame) != ('b', 4931):
                raise
            proof = None
        else:
            assert _hash(replay) == _hash(b.provenance)
            proof = _hash([key, replay])
        rows.append(dict(session=label, frame=frame, hand=replay['hand_id'], proof=proof))
    assert len(rows) == 408 and sum(x['proof'] is not None for x in rows) == 407
    raw = json.dumps(dict(counters=COUNTERS, sources=SOURCES, rows=rows),
                     sort_keys=True, indent=2).encode()
    return raw


if __name__ == '__main__':
    raw = build(Path(sys.argv[1]))
    print(hashlib.sha256(raw).hexdigest())
    (REPORTS/'evidence61.json').write_bytes(raw)
