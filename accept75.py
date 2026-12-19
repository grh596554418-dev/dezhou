"""Replay corrected inputs through a withdrawn training widget. No capture or archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep
from unittest.mock import patch
import tkinter as tk

from accept74 import check, ROOT, HandProfileSnapshot, iter_corrected, digest
from poker_ai_pro.offline_review import panel
from poker_ai_pro.live_panel_version import LIVE_PANEL_VERSION
from poker_ai_pro.offline_review.unified69 import ranked


def history_sha(db):
    expected = json.loads((ROOT / 'replay68.json').read_bytes())['history_sha']
    assert hashlib.sha256(db.read_bytes()).hexdigest() == expected
    return expected


def inputs(root):
    refs = {r['key']: r for r in json.loads((ROOT / 'accept74.json').read_bytes())['runs']}
    results = {}
    for session, frame, record in iter_corrected(root):
        key = f'{session}{frame}_21'
        if key in refs:
            assert digest(record['input_snapshot']) == refs[key]['baseline']['input_sha256']
            results[key] = record
    assert list(results) == list(refs) and len(results) == 24
    return results, refs


def show(view, record, db, path):
    rep = record['input_snapshot']['replay']
    before = digest(record)
    advice = view.training_advice
    t0 = perf_counter_ns()
    snap = HandProfileSnapshot().pin(db, rep['hand_id'], rep['timestamp'])
    try:
        view.g54.profile_snapshot = snap
        view.training_result = record
        refresh_at = 0
        # Hold the exact decision constant, renewing its two-second frame lease.
        # This is a measured worker + event-loop test, not OCR or monitor latency.
        while advice.rendered is None:
            now = perf_counter_ns()
            assert now - t0 < 8_000_000_000, (rep['frame'], advice.decision)
            if now >= refresh_at:
                view.show_training_frame(rep['frame'], path, now + 2_000_000_000)
                refresh_at = now + 700_000_000
            view.root.update()
            if not advice.rendered:
                assert advice.pending, (rep['frame'], advice.decision)
                sleep(.003)
        elapsed = (perf_counter_ns() - t0) / 1e6
        q, _ = advice.rendered
        decision = advice.decision
        assert view.training_text.cget('text') == decision['text']
        assert digest(record) == before and elapsed < 8000
        check(q)
        assert q['baseline']['input_sha256'] == digest(record['input_snapshot'])
        if q['baseline']['level'] == 'blocked':
            assert decision['status'] == 'missing_total' and not decision['actions']
        else:
            rows = ranked(q)[1]
            assert decision['source'] == 'estimate' and 1 <= len(decision['actions']) <= 3
            assert [(x['action'], x['target']) for x in decision['actions']] == [
                (x['action'], x['target']) for x in rows]
        return dict(street=q['street'], n=q['samples'], widget_ms=round(elapsed, 1),
                    compute_ms=round(q['worker_timing_ms']['compute'], 1), decision=decision,
                    baseline=q['baseline'], future=q.get('future72'),
                    groups=sum(bool(x['chosen_group']) for x in q['history_responses'].values()),
                    personal=sum(bool(x.get('chosen_personal')) for x in q['history_responses'].values()))
    finally:
        snap.db.close()
        view.clear_training()
        assert not advice.decision['actions'] and not advice.rendered


def run(root):
    db = root / 'poker_ai_pro_history.sqlite'
    initial = history_sha(db)
    records, refs = inputs(root)
    args = argparse.Namespace(demo=True, ldplayer=True, ldplayer_training=True,
                              blinds='3/6', game='classic-squid')
    ui = tk.Tk()
    ui.withdraw()
    with patch.object(panel, 'source_frames', return_value=iter(x for x in ())):
        view = panel.Panel(ui, args, None, None)
    results = []
    try:
        assert ui.title().endswith(f'版本 {LIVE_PANEL_VERSION}')
        assert view.g54.strategy is None
        view.g54.history = db
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / 'log.jsonl'
            for key, record in records.items():
                row = show(view, record, db, log)
                assert row['baseline']['level'] == refs[key]['baseline']['level']
                results.append(dict(key=key, **row))
                print(key, row['baseline']['level'], row['n'], row['compute_ms'], row['widget_ms'], flush=True)
            lines = list(map(json.loads, log.read_bytes().splitlines()))
            for row, entry in zip(results, lines, strict=True):
                assert row['decision'] == entry['decision'] and entry['text'] == row['decision']['text']
                assert row['baseline'] == entry['baseline']
                assert entry['decision_frame'] == entry['frame'] == int(row['key'][1:-3])
    finally:
        view.close()
    assert history_sha(db) == initial
    summary = dict(levels=Counter(x['baseline']['level'] for x in results),
                   samples=Counter(x['n'] for x in results),
                   overlap=sum(x['decision'].get('sampling_overlap') is True for x in results))
    for name in ('compute_ms','widget_ms'):
        times = sorted(x[name] for x in results)
        summary[name] = dict(median=round((times[11]+times[12])/2, 2),
                             p95=times[22], maximum=times[-1], over_2s=sum(t>=2000 for t in times))
    print(summary)
    return dict(version=LIVE_PANEL_VERSION, history_sha=initial, summary=summary, runs=results)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'accept75.json')
    args = parser.parse_args()
    report = run(args.root.resolve())
    args.out.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=1), encoding='utf8')
