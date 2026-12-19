"""Append-only seed allocation, checkpoints and local offline training records."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path

from . import batch115 as batch, training121, search118


def _root(root):
    return Path(root).expanduser().resolve() if root is not None else batch.home().resolve()


def _history(root):
    """Existing legacy runs can predate a common ledger. Skip their full spans."""
    for path in (root/"runs").glob("run-*/manifest.json"):
        row = batch.read(path)
        yield row["seed"]+row["hands"]
    for path in (root/"engine121"/"checkpoints").glob("*/config.json"):
        yield batch.read(path)["data"]["stop_seed"]
    for path in (root/"reports").glob("*.json"):
        item = batch.read(path)
        row = item["result"]
        if "stop_seed" in row:
            yield row["stop_seed"]
        elif "seed" in row and "units" in row:
            yield row["seed"]+row["units"]


def claim(count,*,root=None,role="train",identity=None):
    """Reserve a fresh contiguous interval in the same sequence used by V118.

    An atomic no-replace publish is the linearization point. Losing a race
    requires reading the winning reservation before retry. Crashed jobs keep
    their seeds. A holdout must name the exact frozen training identity.
    """
    batch.integer("count",count)
    if (role not in ("train","holdout") or (role=="train" and identity is not None)
            or (role=="holdout" and (not isinstance(identity,str) or not identity))):
        raise ValueError("Invalid reservation role or frozen identity")
    root = _root(root)
    ledger = root/"holdout119"
    ledger.mkdir(parents=True,exist_ok=True)
    start = max(1_000_000,max(_history(root),default=0))
    index = 0
    while True:
        path = ledger/f"reservation-{index:09d}.json"
        if path.exists():
            previous = batch.read(path)
            start = max(start,previous["stop"])
            index += 1
            continue
        if any(p.name>path.name for p in ledger.glob("reservation-*.json")):
            if path.exists():
                continue
            raise ValueError("Seed ledger contains a gap")
        try:
            batch.publish(path,dict(role=role,start=start,stop=start+count,identity=identity))
            return start
        except FileExistsError:
            continue


@contextmanager
def exclusive(folder):
    """Non-blocking OS lock. Process exit releases it even after a hard crash."""
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".active").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Training directory already in use") from exc
        yield


def prepare(kind="engine",hands=1,*,root=None,squid=False,samples=400,bb=6,max_hands=128):
    if kind not in ("light","engine"):
        raise ValueError("Expected light or engine")
    if samples is not None:
        batch.integer("samples",samples,1,30000)
    batch.configuration(0,hands,squid,None,bb,None,max_hands,1)
    base = _root(root)
    seed = claim(hands,root=base)
    folder = base/"archive123"/f"{seed}-{kind}"
    folder.mkdir(parents=True,exist_ok=False)
    batch.publish(folder/"manifest.json",dict(schema=123,kind=kind,seed=seed,hands=hands,
                  squid=squid,samples=samples,bb=bb,max_hands=max_hands,rules=training121._rules()))
    return folder


def execute(path,*,progress=None):
    folder = Path(path).resolve()
    if not (folder/"manifest.json").is_file() or folder.parent.name!="archive123":
        raise ValueError("Expected an existing offline archive")
    base = folder.parent.parent
    with exclusive(folder):
        c = batch.read(folder/"manifest.json")
        if c["schema"]!=123 or folder.name!=f"{c['seed']}-{c['kind']}":
            raise ValueError("Invalid archive identity")
        final = folder/"result.json"
        if final.exists():
            return batch.read(final)
        if c["rules"]!=training121._rules():
            raise ValueError("Training code changed since checkpoint")
        ledger = base/"holdout119"
        search118.reserve(ledger,"train",c["seed"],c["seed"]+c["hands"],None)
        options = {k:c[k] for k in ("seed","hands","squid","bb","max_hands")}
        if c["kind"]=="engine":
            report = training121.run(**options,samples=c["samples"],ledger=ledger,
                                     checkpoint=folder/"hands",progress=progress)
        else:
            runs = folder/"runs"
            report = batch.run(**options,root=runs,workers=1,batch_size=1,progress=progress,
                               resume=any(runs.glob("run-*/manifest.json")))
        out = dict(directory=str(folder),config=c,report=report)
        batch.publish(final,out)
        return out


def start(kind="engine",hands=1,*,progress=None,**options):
    return execute(prepare(kind,hands,**options),progress=progress)


def main():
    p = argparse.ArgumentParser(description="Automatic seed allocation and resumable local practice")
    p.add_argument("--kind",choices=("light","engine"),default="engine")
    p.add_argument("--hands",type=int,default=1)
    p.add_argument("--samples",type=int,default=400)
    p.add_argument("--squid",action="store_true")
    p.add_argument("--root",type=Path)
    p.add_argument("--resume",type=Path)
    a = p.parse_args()
    directory = a.resume or prepare(a.kind,a.hands,root=a.root,samples=a.samples,squid=a.squid)
    print("Archive",directory,flush=True)
    execute(directory,progress=lambda n,t:print(f"{n}/{t}",flush=True))
    print(directory/"result.json")


if __name__=="__main__":
    main()
