"""Presentation helpers for the existing desktop capture and its current recording."""
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path

from ..seat_rules import CLOCKWISE_SEATS

STAGES={"closing":"封存录像","validating":"检查录像","reading":"复核牌局","pending":"整理待定记录",
        "importing":"写入已核实手牌","completed":"归档完成","failed":"归档失败"}


def explain(error):
    """Short operator-facing reason. Keep the original exception in the detail view."""
    text=str(error).lower()
    for token,reason in (
        ("database is locked","数据库正在使用"),
        ("permission","文件访问被拒绝"),
        ("no space","存储空间不足"),
        ("differs from the closed","录像或证据在封存后发生变化"),
        ("sealed","录像未完成封存"),
        ("frame count","录像帧数或帧率与采集记录不符"),
        ("frame evidence","画面与采集证据不一致"),
        ("timestamp","帧时间异常"),
        ("identity","座位身份记录异常"),
        ("verified hand","手牌与结算证据不符"),
        ("capture_unavailable","无法读取模拟器画面"),
        ("layout_mismatch","模拟器窗口尺寸不匹配")):
        if token in text:
            return reason
    if isinstance(error,FileNotFoundError):
        return "缺少所需文件"
    if isinstance(error,OSError):
        return "读写文件失败"
    if isinstance(error,ValueError):
        return "记录或参数校验失败"
    return "处理异常，详见录制详情"


def duration(nanoseconds):
    seconds=max(0,nanoseconds//1_000_000_000)
    hours,rest=divmod(seconds,3600)
    minutes,seconds=divmod(rest,60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def opponent_wager(payload, observed, result=None, order=CLOCKWISE_SEATS):
    """Only label an aggression when the current street total corroborates it."""
    readings=payload.get("table_readings") or {}
    status=payload.get("status") or {}
    street,hand=status.get("street"),status.get("hand")
    if (not hand or not street or readings.get("surface")!="table" or status.get("state")!="ok"
            or status.get("frame")!=readings.get("frame") or tuple(readings.get("boundary",())[-2:])!=(hand,street)):
        return ""
    if result and result.get("ledger_status")=="READY":
        snapshot=result.get("input_snapshot") or {}
        replay=snapshot.get("replay") or {}
        state=snapshot.get("state") or {}
        if replay.get("hand_id")!=hand or state.get("hand_id")!=hand or state.get("street")!=street:
            return ""
        moves=replay.get("panel_route") or ()
        hero=replay.get("hero_seat",1)
    elif observed.hand==hand:
        moves=observed.actions
        hero=1
    else:
        return ""
    for move in reversed(moves):
        row=asdict(move) if is_dataclass(move) else move
        if not isinstance(row,dict):
            return ""
        if row.get("street")!=street:
            return ""
        kind=row.get("kind")
        if kind in ("call","check","fold"):
            continue
        seat,amount=row.get("seat"),row.get("amount")
        if (kind not in ("bet","raise") or seat==hero or type(seat) is not int or seat not in order
                or type(amount) is not int or amount<=0):
            return ""
        table=readings.get("seats",())
        if len(table)!=9 or table[seat-1].get("seat")!=seat:
            return ""
        item=table[seat-1].get("bet",{})
        target=item.get("value")
        if (item.get("status")!="known" or item.get("prior_contribution")
                or type(target) is not int or target<amount or (kind=="bet" and amount!=target)
                or any(b["value"]>target for b in (o.get("bet",{}) for o in table)
                       if b.get("status")=="known" and type(b.get("value")) is int)):
            return ""
        if result and result.get("ledger_status")=="READY":
            totals=state.get("contributions")
            if not totals or len(totals)!=9 or totals[seat-1]!=target:
                return ""
        label="下注" if kind=="bet" else "加注到"
        change=f"（本次投入 {amount}）" if amount!=target else ""
        return f"对手 · {order.index(seat)+1}号位 {label} {target}{change}"
    return ""


@dataclass
class Session:
    """One recording only. A single worker publishes snapshots, Tk reads them."""
    video: Path
    count: int
    elapsed: str
    progress: dict=field(default_factory=dict)
    sealed: bool=False
    error: str=""

    def note(self,report):
        self.progress=dict(report)

    def run(self,recording,archive_db,history_db):
        from .live_recording import archive_recording
        if recording is not None:
            stream = vars(recording).get("continuous176") if hasattr(recording,"__dict__") else None
            try:
                recording.close()
            finally:
                if stream is not None:
                    stream.close()
            self.sealed=True
        if not self.sealed:
            raise ValueError("录像未封存")
        if not self.count:
            return None
        if recording is not None and self.video.is_file():
            # Already on the archive worker. The primary MP4 and all evidence
            # paths keep their original frame numbering and hashes.
            from .playback213 import after_stop
            self.playback213 = after_stop(self.video)
        return archive_recording(self.video,archive_db,history_db,progress=self.note)

    def summary(self):
        info=self.progress
        label=STAGES.get(info.get("stage"),"准备归档")
        total=info.get("total") or self.count
        attempt=info.get("attempt")
        suffix=f" · 第 {attempt} 次" if attempt else ""
        return f"{label} · {info.get('processed',0)}/{total} 帧 · {self.elapsed}{suffix}"

