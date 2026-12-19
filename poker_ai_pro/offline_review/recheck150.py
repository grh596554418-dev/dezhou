"""User-initiated offline review, never allowed to replace a panel action."""
from contextlib import closing
from copy import deepcopy
import sqlite3
from types import SimpleNamespace

from ..base73 import digest,run
from .unified69 import estimate,LABELS


def _choice(result,record):
    decision = estimate(result,lambda _:"",require_verified=True,snapshot=record["input_snapshot"])
    if (decision.get("status")!="ready" or decision["verify81"]["status"]!="verified"
            or decision.get("level")!="B" or not decision.get("ev95")):
        raise ValueError("本次输入或结算未通过复核")
    review = decision["ev95"]
    selected = review["candidates"][review["leader_policy"]]
    return (selected["plan"],selected["target"]),review


def recheck(record,original,*,seeds=(79,313),image=None):
    """Independent RNG streams, same conditioned history and formal model."""
    raw = record["input_snapshot"]
    primary,review = _choice(original,record)
    base = original["baseline"]
    if base["method"]!="restricted_maximin":
        raise ValueError("给定范围已枚举，无需追加抽样")
    seeds = tuple(seeds)
    if (not seeds or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds)
            or base["seed"] in seeds):
        raise ValueError("复核种子必须独立且不重复")
    meta = original.get("profile_snapshot")
    if bool(base.get("history_available"))!=bool(meta) or bool(meta)!=bool(image):
        raise ValueError("缺少同一手的历史快照")
    results = []
    with closing(sqlite3.connect(":memory:")) as connection:
        options = {}
        if meta:
            connection.deserialize(image)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            options.update(history_db="pinned-review",profile_snapshot=SimpleNamespace(
                db=connection,cutoff=meta["cutoff"],metadata=lambda:meta))
        for seed in seeds:
            q = run(record,seed=seed,**options)
            move,new = _choice(q,record)
            if q["baseline"]["input_sha256"]!=base["input_sha256"] or q["baseline"]["seed"]!=seed:
                raise ValueError("复核输入或随机种子不匹配")
            old = next((r for r in new["candidates"] if (r["plan"],r["target"])==primary),None)
            status = ("same" if move==primary else "size" if move[0]==primary[0] else "action")
            results.append(dict(seed=seed,samples=q["samples"],move=list(move),change=status,
                neutral_gap=None if old is None else max(r["total_ev"] for r in new["candidates"])-old["total_ev"],
                verified=True,sampling=new["stability110"]["sampling"]["status"]))
    if digest(raw)!=base["input_sha256"]:
        raise ValueError("输入发生变化")
    return dict(hand=raw["state"]["hand_id"],frame=raw["replay"]["frame"],primary=list(primary),
                input_sha256=base["input_sha256"],original_seed=base["seed"],history=bool(meta),
                high_risk=review["causes149"]["high_risk"],trials=results,
                stable=all(r["change"]=="same" for r in results))


def describe(report):
    change={"same":"主选一致","size":"金额不同","action":"行动或过牌计划不同"}
    lines=[f"历史复核 · 手号 {report['hand']} · 帧 {report['frame']}",
           "沿用相同模型及输入，仅更换采样种子。复核结果不会替换当前建议。"]
    for r in report["trials"]:
        kind,target=r["move"]
        label="过牌后不再投入" if kind=="CHECK_FREE" else LABELS[kind]
        amount="" if kind in ("CHECK","CHECK_FREE","FOLD") else str(target)
        gap="原计划未保留" if r["neutral_gap"] is None else f"原计划中性差距 {r['neutral_gap']:.2f} 筹码"
        lines.append(f"种子 {r['seed']} · {r['samples']} 次 · {label}{amount} · {change[r['change']]} · {gap}")
    return "\n".join(lines)


def install(panel,tab):
    """Capture exactly the adopted job on click. All UI work stays on Tk."""
    import tkinter as tk
    from tkinter import ttk
    from concurrent.futures import ThreadPoolExecutor
    button=ttk.Button(tab,text="独立复核本次主选")
    button.pack(anchor="w",padx=8,pady=3)
    def start():
        advice=panel.training_advice
        win=tk.Toplevel(panel.root)
        win.title("独立复核 · 历史快照")
        label=ttk.Label(win,wraplength=600,justify="left",padding=16)
        label.pack()
        if (not advice.rendered or advice.decision.get("status")!="ready" or
                not advice.decision.get("ev95") or not getattr(advice,"job_snapshot",None)):
            label.configure(text="请在策略依据显示有效估算时点击复核。")
            return
        data=advice.rendered[0]
        record=dict(input_snapshot=deepcopy(advice.job_snapshot))
        image=advice.snapshot_bytes if data.get("profile_snapshot") else None
        label.configure(text="正在使用独立样本复核本次历史快照…")
        button.configure(state="disabled")
        worker=ThreadPoolExecutor(max_workers=1)
        job=worker.submit(recheck,record,deepcopy(data),image=image)
        worker.shutdown(wait=False)
        def poll():
            if not job.done():
                button.after(150,poll)
                return
            button.configure(state="normal")
            if not win.winfo_exists():
                return
            try:
                text=describe(job.result())
            except Exception as error:
                text=f"历史复核未完成 · {error}"
            label.configure(text=text)
        button.after(150,poll)
    button.configure(command=start)
