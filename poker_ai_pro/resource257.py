"""Cooperative resource limits for this offline training thread and its own workers."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import os
from pathlib import Path
import shutil
from time import monotonic, process_time, sleep

from . import batch115 as batch


MB=1024**2
ACTIVE=ContextVar("training_resource257",default=None)


def panel_active():
    """Match the known Windows panel title prefix, without reading table contents."""
    if os.name!="nt":
        return False
    from ctypes import wintypes
    prefix="Poker AI Pro | 模拟下注面板 | 版本 "
    found=False
    user=ctypes.windll.user32
    title=ctypes.create_unicode_buffer(len(prefix)+1)
    callback=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
    @callback
    def visit(window,_):
        nonlocal found
        hwnd=wintypes.HWND(window)
        if user.IsWindowVisible(hwnd) and user.GetWindowTextW(hwnd,title,len(title)):
            found=title.value==prefix
        return not found
    user.EnumWindows(visit,0)
    return found


def memory_mb():
    """Current working set of this process only, never inspect another process."""
    if os.name=="nt":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[("size",wintypes.DWORD),("faults",wintypes.DWORD),
                      ("peak",ctypes.c_size_t),("working",ctypes.c_size_t),
                      ("rest",ctypes.c_size_t*6)]
        stats=Counters()
        stats.size=ctypes.sizeof(stats)
        if ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1),ctypes.byref(stats),stats.size):
            return stats.working/MB
    elif Path("/proc/self/statm").exists():
        return int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")/MB
    return None


def checkpoint(verified=False):
    budget=ACTIVE.get()
    if budget is not None and verified:
        budget.decisions+=1
    return budget is not None and budget.check()


class Budget:
    def __init__(self,root,deadline,workers,*,cpu_percent=100,min_free_mb=512,max_memory_mb=None):
        batch.integer("CPU占用百分比",cpu_percent,1,100)
        batch.integer("最低可用磁盘空间",min_free_mb,0)
        if max_memory_mb is not None:
            batch.integer("单进程内存上限",max_memory_mb)
        self.settings=dict(cpu_percent=cpu_percent,min_free_mb=min_free_mb,max_memory_mb=max_memory_mb)
        self.root=Path(root)
        self.stop=self.root/"center135"/"STOP"
        self.workers=workers
        self.deadline=deadline
        self.reason=None
        self.panel=False
        self.panel_seen=False
        self.last_poll=float("-inf")
        self.free_mb=self.rss_mb=self.peak_mb=None
        self.slept=0.
        self.begin(0)

    def begin(self,completed):
        self.decisions=0
        self.initial=completed
        self.started=self.wall=monotonic()
        self.started_cpu=self.cpu=process_time()

    @contextmanager
    def activate(self):
        token=ACTIVE.set(self)
        try:
            yield
        finally:
            ACTIVE.reset(token)

    @property
    def percent(self):
        return min(self.settings["cpu_percent"],30 if self.panel else 100)

    @property
    def capacity(self):
        return min(self.workers,1 if self.panel else (os.cpu_count() or 1))

    def poll(self,force=False):
        now=monotonic()
        if self.reason or not force and now-self.last_poll<.5:
            return
        self.last_poll=now
        try:
            self.panel=panel_active()
            self.panel_seen|=self.panel
            self.free_mb=shutil.disk_usage(self.root).free//MB
            self.rss_mb=memory_mb()
            if self.rss_mb is not None:
                self.peak_mb=max(self.peak_mb or 0,self.rss_mb)
            if self.free_mb<self.settings["min_free_mb"]:
                self.reason=f"磁盘可用空间不足，已暂停（剩余 {self.free_mb} MB）"
            limit=self.settings["max_memory_mb"]
            if limit and (self.rss_mb is None or self.rss_mb>=limit):
                self.reason=f"内存达到上限或不可测，已暂停（单进程上限 {limit} MB）"
        except OSError as exc:
            self.reason=f"资源监测失败，已暂停（{exc}）"

    def check(self,force=False):
        """Pace completed CPU work at decision, hand and job boundaries, not the whole OS."""
        self.poll(force)
        while not self.reason and not self.stop.exists():
            now=monotonic()
            if now>=self.deadline:
                break
            used=process_time()
            debt=(used-self.cpu)*100/self.percent-(now-self.wall)
            if self.percent==100 or debt<.003:
                if now-self.wall>=.05 or self.percent==100:
                    self.wall,self.cpu=now,used
                return False
            sleep(min(.2,debt,self.deadline-now))
            self.slept+=monotonic()-now
            self.poll()
        return True

    def status(self,done,target=None):
        elapsed=max(.000001,monotonic()-self.started)
        rate=max(done-self.initial,0)/elapsed
        left=None if self.deadline-self.started>=1e11 else max(0.,self.deadline-monotonic())
        eta=max(target-done,0)/rate if rate and target else None
        cpu=(process_time()-self.started_cpu)*100/elapsed
        rss="未知" if self.rss_mb is None else f"{self.rss_mb:.1f} MB"
        speed=f"{done}/{target} 项，{rate*60:.2f} 项/分" if target else f"{done} 周期，{rate*3600:.2f} 周期/小时"
        if target:
            speed+="，预计剩余 "+(f"{eta:.0f} 秒" if eta is not None else "待估")
        if left is not None:
            speed+=f"，预算剩余 {left:.0f} 秒"
        if self.decisions:
            speed+=f"，本次核验 {self.decisions} 个决策（{60*self.decisions/elapsed:.1f} 个/分）"
        text=(f"{speed}，主进程 CPU {cpu:.1f}%（每进程单核目标 ≤{self.percent}%），"
              f"并发上限 {self.capacity}，主进程内存 {rss}，磁盘剩余 {self.free_mb} MB")
        if self.panel:
            text+="，检测到面板，已降载"
        return dict(**self.settings,reason=self.reason,panel_active=self.panel,panel_seen=self.panel_seen,
                    active_limit=self.capacity,cpu_limit=self.percent,main_cpu_percent=cpu,
                    free_mb=self.free_mb,memory_mb=self.rss_mb,peak_mb=self.peak_mb,
                    throttled_seconds=self.slept,done=done,target=target,per_second=rate,
                    verified_decisions=self.decisions,decisions_per_minute=60*self.decisions/elapsed,
                    target_remaining_seconds=eta,budget_remaining_seconds=left,text=text)


def worker(job):
    function,item,root,deadline,settings=job
    budget=Budget(root,deadline,1,**settings)
    with budget.activate():
        if budget.check():
            return False,None,budget.reason,budget.peak_mb,0
        value=function(item)
        budget.check(force=True)
        return True,value,budget.reason,budget.peak_mb,budget.decisions
