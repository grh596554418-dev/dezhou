"""Reproduce the B669 discrepancy using only the verified frame-676 prefix."""
from argparse import ArgumentParser
from contextlib import closing
import hashlib
import json
from pathlib import Path

from ..base73 import digest,run
from ..g54_conditioning import HandProfileSnapshot
from .recheck150 import _choice,describe,recheck

INPUT = "ac693006d72e63ba849ad3e6acb856d05d263ac8c15b5e426d479ef21887fe83"
HISTORY = "4c888411160de8643d2fbaf55aa0cbc2fdbd97bb0dcf0510f2d22ca6d8f38eac"


def fixture():
    raw=json.loads(Path(__file__).with_suffix(".json").read_bytes())
    if digest(raw)!=INPUT or raw["replay"]["frame"]!=676:
        raise ValueError("B669 输入哈希或帧号不一致")
    return dict(input_snapshot=raw)


def reproduce(db):
    record=fixture()
    replay=record["input_snapshot"]["replay"]
    db=Path(db)
    if not db.is_file() or hashlib.sha256(db.read_bytes()).hexdigest()!=HISTORY:
        raise ValueError("需要历史基准库副本，当前数据库与原始记录不同")
    profile=HandProfileSnapshot().pin(db,replay["hand_id"],replay["timestamp"])
    with closing(profile.db):
        if list(profile.metadata()["audit_revision"])!=replay["profile_snapshot"]["audit_revision"]:
            raise ValueError("B669 画像审计版本不一致")
        result=run(record,history_db=db,profile_snapshot=profile,seed=21)
        initial,review=_choice(result,record)
        report=recheck(record,result,image=profile.db.serialize())
    if report["input_sha256"]!=INPUT or not report["history"]:
        raise ValueError("B669 复算未绑定原始输入及画像")
    return dict(report,initial_samples=result["samples"],history_sha256=HISTORY,
                causes=review["causes149"],collapse=review["collapse151"],
                v110_lead=["RAISE",235],matches_v110=initial==("RAISE",235))


def main():
    parser=ArgumentParser(description="B669 历史主选复核 · 保持同一输入及画像")
    parser.add_argument("--db",type=Path,default=Path(__file__).resolve().parents[2]/"poker_ai_pro_history.sqlite",
                        help="与原回归一致的只读历史库副本")
    parser.add_argument("--json",action="store_true",help="输出机器可读明细")
    opts=parser.parse_args()
    try:
        row=reproduce(opts.db)
    except (ValueError,OSError) as err:
        parser.error(str(err))
    if opts.json:
        print(json.dumps(row,ensure_ascii=False,allow_nan=False))
    else:
        print("B669 · 种子 21 ·",row["initial_samples"],"次 · 与 V110 加到 235",
              "一致" if row["matches_v110"] else "不同")
        print(describe(row))
        print("独立样本结论一致" if row["stable"] else "不同种子仍有分歧，请保留不确定性。")


if __name__=="__main__":
    main()
