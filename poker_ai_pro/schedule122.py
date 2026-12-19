"""Offline time-boxed jobs. One or two workers, no queue beyond active tasks."""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from itertools import count
from math import isfinite
import multiprocessing as mp
from pathlib import Path
import signal
from time import monotonic


def _child():
    # The parent owns Ctrl+C. Let the current child finish its checkpoint.
    signal.signal(signal.SIGINT,signal.SIG_IGN)


def run(jobs,worker,*,seconds=60,workers=1,stop_file=None,progress=None,collect=True,capacity=None):
    """Dispatch until deadline, exhaustion or cancellation, then drain active jobs.

    progress(zero_based_index,result) may be called out of order. Large runs
    can process results in progress and set collect=False for bounded memory.
    seconds is an admission budget, not a promise to kill an in-flight solve.
    """
    if type(seconds) not in (int,float) or not isfinite(seconds) or seconds<=0:
        raise ValueError("Expected a finite positive time budget")
    if type(workers) is not int or workers not in (1,2):
        raise ValueError("Expected one or two workers")
    stop = None if stop_file is None else Path(stop_file)
    start = monotonic()
    iterator = iter(jobs)
    submitted = completed = 0
    reason = None
    active = {}
    results = {}
    pool = None
    def record(index,value):
        nonlocal completed
        completed += 1
        if collect:
            results[index] = value
        if progress is not None:
            progress(index,value)
    def stopped():
        if stop is not None and stop.exists():
            return "stop_file"
        return "time_budget" if monotonic()-start>=seconds else None
    try:
        if workers==2:
            pool = ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn"),initializer=_child)
        while not reason or active:
            try:
                while not reason and len(active)<workers:
                    if capacity is not None:
                        slots=capacity()
                        if slots<=0:
                            reason="resource_limit"
                            break
                        if len(active)>=slots:
                            break
                    reason = stopped()
                    if reason:
                        break
                    try:
                        job = next(iterator)
                    except StopIteration:
                        reason = "exhausted"
                        break
                    reason = stopped()
                    if reason:
                        break
                    i = submitted
                    submitted += 1
                    if pool is None:
                        record(i,worker(job))
                    else:
                        active[pool.submit(worker,job)] = i
                if active:
                    done,_ = wait(active,timeout=.2,return_when=FIRST_COMPLETED)
                    for future in done:
                        record(active.pop(future),future.result())
                    reason = reason or stopped()
            except KeyboardInterrupt:
                reason = "interrupted"
    finally:
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=True)
    elapsed = monotonic()-start
    return dict(reason=reason,workers=workers,seconds=seconds,elapsed=elapsed,
                submitted=submitted,completed=completed,overrun=max(0.,elapsed-seconds),
                results=[results[i] for i in sorted(results)])


def _block(job):
    from .bots113 import play_hand
    seed,n = job
    net = [0]*9
    rake = 0
    for i in range(n):
        result = play_hand(seed+i,button=1+(-(seed+i))%9)
        rake += result.rake
        for s,v in result.net.items():
            net[s-1] += v
    if sum(net)+rake:
        raise ArithmeticError("Unbalanced training batch")
    return dict(hands=n,rake=rake,net=net)


def benchmark(*,seconds=5,workers=1,seed=122,stop_file=None):
    from .batch115 import integer
    integer("seed",seed,0)
    total = dict(hands=0,rake=0,net=[0]*9)
    def tally(_,row):
        total["hands"] += row["hands"]
        total["rake"] += row["rake"]
        for i,x in enumerate(row["net"]):
            total["net"][i] += x
    stats = run(((n,16) for n in count(seed,16)),_block,seconds=seconds,
                workers=workers,progress=tally,collect=False,stop_file=stop_file)
    return dict(stats,**total,seed=seed,hands_per_second=total["hands"]/max(stats["elapsed"],1e-9))


def main():
    parser = argparse.ArgumentParser(description="Time-boxed offline nine-bot practice")
    parser.add_argument("--seconds",type=float,default=5)
    parser.add_argument("--workers",type=int,choices=(1,2),default=1)
    parser.add_argument("--seed",type=int,default=122)
    parser.add_argument("--stop-file",type=Path)
    args = parser.parse_args()
    report = benchmark(**vars(args))
    import json
    print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    mp.freeze_support()
    main()
