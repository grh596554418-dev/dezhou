"""Bounded timing telemetry. All timestamps are process perf_counter_ns readings.

The endpoint is Tk widget configuration/idle processing. No compositor, physical
screen change, user reaction time or video playback timestamp is observed.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json

LIMIT = 512


def buffer(benchmark):
    # Explicit benchmark reports have a user-selected, finite frame count.
    return [] if benchmark else deque(maxlen=LIMIT)


def ms(start, end):
    return (end-start)/1e6 if start is not None and end is not None and end>=start else None


def stages(start, decoded, vision, state, analysis, rec_start, rec_end, widgets, source, ledger_ms=None):
    return dict(source=source,clock="perf_counter_ns",capture_ns=start,snapshot_ns=decoded,
                capture_ms=ms(start,decoded),vision_ms=ms(decoded,vision),state_ms=ms(vision,state),
                analysis_ms=ms(state,analysis),payload_ms=ms(analysis,rec_start),
                recommendation_ms=ms(rec_start,rec_end),ledger_ms=ledger_ms,preview_ms=ms(rec_end,widgets),
                widgets_start_ns=widgets)


def completed(stages, end):
    return dict(stages,widgets_ns=end,endpoint="frame_widgets_idle",
                widgets_ms=ms(stages["widgets_start_ns"],end),
                snapshot_to_widgets_ms=ms(stages["snapshot_ns"],end),
                capture_to_widgets_ms=ms(stages["capture_ns"],end))


class Window:
    """Track one decision key across frame refreshes and same-frame polls."""
    def __init__(self,key,request):
        self.key=key
        self.first=self.latest=request
        self.frames=1
        self.polls=0

    def observe(self,request):
        if request is self.latest:
            self.polls+=1
        else:
            self.frames+=1
            self.latest=request

    def report(self,advice,start,widget_start,end,changed):
        data=advice.rendered[0] if isinstance(advice.rendered,tuple) else {}
        worker=data.get("worker_timing_ms") or {}
        ready=data.get("worker_completed_ns")
        picked=getattr(advice,"picked_ns",None) if ready is not None else None
        output=dict(clock="perf_counter_ns", endpoint="advice_widgets_idle" if changed else "advice_unchanged",
                    first_frame=self.first["frame"],frame=self.latest["frame"],frames=self.frames,
                    polls=self.polls,widget_changed=changed,widget_ns=end,widget_ms=ms(widget_start,end),
                    queue_ms=worker.get("queue"),compute_ms=worker.get("compute"),
                    worker_completed_ns=ready,picked_ns=picked,poll_ms=ms(ready,picked),
                    decision_ms=ms(max(start,picked) if picked is not None else start,widget_start),
                    frame_phase="first" if self.frames==1 else "continuation")
        for label,request in (("first",self.first),("latest",self.latest)):
            output[label]=request
            for stage in ("capture","snapshot","request"):
                output[f"{label}_{stage}_to_widget_ms"]=ms(request.get(stage+"_ns"),end)
        return output


class Stream:
    """Keep slow telemetry I/O off Tk. Bound outstanding work, count failures."""
    def __init__(self,capacity=64):
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="latency80")
        self.capacity=capacity
        self.pending=deque()
        self.dropped=0
        self.failed=0
        self.error=None

    @staticmethod
    def write(path,row):
        with path.open("a",encoding="utf8") as stream:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")

    def collect(self):
        while self.pending and self.pending[0].done():
            error=self.pending.popleft().exception()
            if error is not None:
                self.failed+=1
                self.error=str(error)

    def submit(self,path,row):
        self.collect()
        if len(self.pending)>=self.capacity:
            self.dropped+=1
            return
        entry=dict(row,dropped=self.dropped,failed=self.failed)
        self.pending.append(self.pool.submit(self.write,path,entry))

    def close(self):
        self.pool.shutdown()
        self.collect()

