"""Tk desktop review for local media and explicitly labelled hypotheses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import math
import sqlite3
import sys
import tkinter as tk
from dataclasses import asdict, is_dataclass, replace
from fractions import Fraction
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from tkinter import ttk

from PIL import Image, ImageTk

from ..calibration import H5_831, H5_ENCODED_SIZE, LAYOUTS, NATIVE_LAYOUT
from ..capture import CaptureError
from ..input_size import TARGET_SIZE
from ..inspection import offline_frames
from ..state import StateTracker, TableState
from ..vision import LegacyVision
from . import demo, latency80, desktop82, integrity87, health88, recover138
from .archive_queue import ArchiveQueue
from .stop267 import Stop267
from .decision_inputs import select_inputs
from .identities import HistoryDirectory, SeatIdentities, SeatIdentity
from .observed_route import ObservedRoute
from .ranges import estimate_ranges
from .flicker186 import Visible, SETTLE_NS
from .control187 import DisplayClock, fast_hold
from . import grade212, display222
from .readouts import CLOCKWISE_SEATS, HandPositions, TableReadouts, advice_notes, edit_player, ledger_badge, shown, table_readings
from ..participants215 import DisplayState
from .review import FRESH_NS, Review, review_frame, with_history
from .unified69 import formal_label


LIVE_FRAME_NS = 2_000_000_000
DEFAULT_HISTORY = Path(__file__).resolve().parents[2] / "poker_ai_pro_history.sqlite"
DEFAULT_REPLAY_DB = DEFAULT_HISTORY.with_name("poker_ai_pro_replay.sqlite")
TRAINING_BUNDLE = DEFAULT_HISTORY.parent / "verified_solver" / "bundle.json"


def training_engine(args):
    """Enable formal output on a training table without substituting research data."""
    from ..formal_preflight import inspect_bundle
    from ..live_g54 import LiveG54
    params = DEFAULT_HISTORY, args.blinds, args.game
    path = getattr(args, "g54_bundle", None)
    if path is None and not TRAINING_BUNDLE.is_file():
        return LiveG54(*params), "未找到策略包 · 模拟引擎仍可独立核验局面"
    try:
        engine = LiveG54(*params, path or TRAINING_BUNDLE)
        count = inspect_bundle(engine)
        return engine, f"翻前策略包预检通过（{count} 个场景），等待逐帧匹配"
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError, sqlite3.Error) as exc:
        return LiveG54(*params), f"策略包不可用（{exc}） · 模拟引擎仍可独立核验局面"


def scenario_at(data, index, synthetic=False):
    if data is None:
        return None
    if synthetic:
        return data | {"frame": index}
    if "frames" not in data:
        return data
    current = data["frames"].get(str(index))
    return None if current is None else current | {"source_sha256": data["source_sha256"], "frame": index}


def default_json(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Fraction):
        return {"exact": str(value), "decimal": float(value)}
    raise TypeError(type(value).__name__)


def json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=2, default=default_json)


def panel_payload(observation, state, review, identities=()):
    surface = observation.fields.get("surface")
    visual_turn = observation.fields.get("hero.to_act")
    inputs = review.inputs or select_inputs(observation, state, identities)
    readings = table_readings(observation, state, identities, review.references, inputs)
    wagers = {f"seat.{row['seat']}.bet": row["bet"] for row in readings["seats"]}
    price = dict(review.price)
    call_cost = dict(review.ledger).get("call_cost", price.get("call_cost"))
    return {
        "status": {"reason": review.reason, "live_advice": False, "frame": observation.frame_id,
                   "table": inputs.value("table_id"), "hand": state.hand_id, "street": state.street,
                   "state": state.status, "pot": inputs.value("pot.total"), "wagers": wagers,
                   "seat_names": tuple(row["identity"].name if row["identity"] else None
                                       for row in readings["seats"]),
                   "surface": surface.value if surface else None,
                   "hero_to_act": inputs.value("hero.to_act"),
                   "visual_hero_to_act": visual_turn.value if visual_turn else None,
                   "call_cost": call_cost},
        "evidence": {key: asdict(field) for key, field in observation.fields.items()},
        "table_readings": readings,
        "ledger": {**dict(review.ledger), "confirmed_wager_evidence": state.wager_evidence,
                   "departed_seat_contributions": state.absent_contributions,
                   "action_route": review.route},
        "analysis": {
            "mode": "offline_hypotheses_only",
            "ranking_visible": bool(review.candidates),
            "candidate_order": review.candidates,
            "scenario_values": review.scenarios,
            "history_references": review.references,
            "input_frame": inputs.frame,
            "missing": review.missing,
            "conflicts": review.conflicts,
            "provisional": review.provisional,
            "call_cost": call_cost,
            "price": price,
            "action_route": review.route,
            "opponent_ranges": review.ranges,
            "range_ev_assumption": dict(review.ledger).get("range_ev_assumption"),
        },
    }


def display_text(key, payload):
    data = payload.get(key, {})
    if not data:
        return ""
    if key == "status":
        lines = [f"Status  {data['reason']}"]
        if "frame" in data:
            turn = {True: "Hero controls active", False: "Hero preselect controls", None: "No confirmed turn"}
            lines += [f"Frame   {data['frame']}", f"Surface {data['surface'] or 'Unknown'}",
                      f"Turn    {turn[data['hero_to_act']]}"]
            if "table" in data:
                lines.append(f"Table   {data['table'] or 'Unknown'}")
            lines += [f"Hand    {data['hand'] or 'Unknown'}", f"Street  {data['street'] or 'Unknown'}",
                      f"Pot     {data['pot'] if data['pot'] is not None else 'Unknown'}",
                      f"Call    {data['call_cost'] if data['call_cost'] is not None else 'Unknown'}",
                      "", "Visible wagers (street total)"]
            for field, value in data["wagers"].items():
                number = value["value"]
                if number is None or number:
                    lines.append(f"Seat {field.split('.')[1]}   {shown(value)}")
        return "\n".join(lines)
    if key == "analysis":
        lines = ["Offline hypotheses only"]
        if data["candidate_order"]:
            order = " / ".join(" = ".join(tie) for tie in data["candidate_order"])
            lines.append(f"Candidate order   {order}")
            by_action = {}
            for _, values in data["scenario_values"]:
                for _, value in values:
                    by_action.setdefault(value.action, []).append(value.net_ev)
            for action, values in by_action.items():
                low, high = min(values), max(values)
                interval = str(low) if low == high else f"{low} to {high}"
                lines.append(f"{action}   EV across hypotheses {interval} chips")
        else:
            lines.append("Candidate order withheld")
        lines.extend(advice_notes(data))
        if data.get("price"):
            lines.append(f"Current call price {data['price']['call_cost']} chips")
        if data.get("range_ev_assumption"):
            lines.append(str(data["range_ev_assumption"]))
        if data.get("action_route"):
            lines.append("\n本次行动路线")
            for row in data["action_route"]:
                amount = f" {row.amount}" if row.amount is not None else ""
                sizing = f" ({row.amount/row.pot_before:.0%} pot)" if row.amount and row.pot_before else ""
                lines.append(f"{row.street} · {row.seat or '未知'}号位 · {row.kind}{amount}{sizing} · 帧 {row.evidence}")
        for opponent in data.get("opponent_ranges", ()):
            samples = "、".join(f"{metric.upper()} {values[1]}手" for metric, values in opponent["history"].items())
            lines.append(f"\n{opponent['seat']}号位范围 {opponent.get('player') or ''} · {opponent['combos']}组合 · "
                         f"{samples or '默认假设，0个历史样本'}")
            lines.append(f"{opponent['prior']} / {opponent['likelihood']}")
            for step in opponent["steps"]:
                move = step["action"]
                for sample in step["examples"]:
                    lines.append(f"{move.street} {move.kind} {move.amount or ''} {' '.join(sample['cards'])} "
                                 f"{float(sample['before']):.3%} → {float(sample['after']):.3%}")
        for row in data["history_references"]:
            role = f"  {row['role']}  {row['hits']}/{row['samples']}  {row['candidate']}" if "role" in row else ""
            lines.append(f"Seat {row['seat']} {row['player']}  {row['metric']}  {row['samples']} opportunities{role}")
        for label, values in data["scenario_values"]:
            lines += ["", str(label or "Unresolved policy")]
            for move, value in values:
                amount = "" if move.amount is None else f" {move.amount} ({move.semantics})"
                ev = "Unknown" if value.net_ev is None else str(value.net_ev)
                lines.append(f"{value.action}: {move.kind}{amount}   Net EV {ev}")
                if value.unresolved:
                    lines.append(", ".join(value.unresolved))
        return "\n".join(lines)
    if key == "ledger" and (data.get("integrity87") or data.get("squid_proof101")):
        notes = [integrity87.describe(data["integrity87"])] if data.get("integrity87") else []
        if data.get("squid_proof101"):
            notes.append(data["squid_proof101"]["detail"])
        return "\n\n".join([*notes,json_text(data)])
    if key == "evidence":
        return json_text({"frame": payload["table_readings"]["frame"],
                          "readings": payload["table_readings"], "raw_fields": data})
    return json_text(data)


def ldplayer_region():
    import ctypes
    from ctypes import wintypes

    user = ctypes.windll.user32
    window = user.FindWindowW("LDPlayerMainFrame", None)
    renderer = user.FindWindowExW(window, None, "RenderWindow", None) if window else None
    rect = wintypes.RECT()
    if not renderer or user.IsIconic(window) or not user.GetWindowRect(renderer, ctypes.byref(rect)):
        raise CaptureError("capture_unavailable", "Open LDPlayer and keep its table visible")
    width, height = rect.right-rect.left, rect.bottom-rect.top
    if height < 960 or width < 540 or abs(width / height - 556 / 984) > .01:
        raise CaptureError("layout_mismatch", "LDPlayer needs a calibrated portrait rendering area")
    return rect.left, rect.top, width, height


def source_frames(args):
    if getattr(args, "desktop", None) or getattr(args, "ldplayer", False):
        from itertools import count
        from mss import ScreenShotError, mss

        with mss() as camera:
            for index in count():
                timestamp = perf_counter_ns()
                x, y, width, height = ldplayer_region() if args.ldplayer else args.desktop
                try:
                    shot = camera.grab(dict(left=x, top=y, width=width, height=height))
                except ScreenShotError as exc:
                    raise CaptureError("capture_unavailable", str(exc)) from exc
                with Image.frombytes("RGB", shot.size, shot.rgb) as crop:
                    frame = crop.resize(H5_ENCODED_SIZE, Image.Resampling.BICUBIC)
                yield index, timestamp, frame, "desktop", "live"
    elif args.demo:
        for index in range(4):
            yield index, index * 100_000_000, Image.new("RGB", TARGET_SIZE, "#13433b"), "demo", "synthetic"
    else:
        yield from offline_frames(args.path, args.start, args.step)


_NICKNAME_INK = tuple(f"seat.{seat}.nickname_signature" for seat in range(1, 10))


def without_nickname_ink(observation):
    """Desktop nameplate texture belongs only to the in-memory identity check."""
    if not any(key in observation.fields for key in _NICKNAME_INK):
        return observation
    fields = observation.fields.copy()
    for key in _NICKNAME_INK:
        fields.pop(key, None)
    return replace(observation, fields=fields)


def engine_identities(rows):
    """Keep seat indices stable while withholding every unconfirmed identity."""
    return tuple(row if (row.status=="known" and type(row.player) is int and row.player>0
                         and isinstance(row.name,str) and row.name.strip())
                 else SeatIdentity(status="empty" if row.status=="empty" else "pending")
                 for row in rows)


def recording_identities(rows):
    # A partial OCR read or a conflicting manual correction must not later
    # become a verified name through ReplayArchive's raw-text fallback.
    return tuple(row if row.status in ("known","new","new_read") and row.name
                 else SeatIdentity() for row in rows)


class Panel:
    def __init__(self, root, args, scenario, source_hash, archive=None):
        self.root = root
        self.desktop = getattr(args, "desktop", None) or getattr(args, "ldplayer", False)
        self.desktop_decision = None
        self.training_advice = self.training_result = self.training_timer = None
        self.training_poll = self.training_frame = None
        self.g54 = None
        self.formal_timer = None
        self.g54_input = None
        self.recording = self.recording_worker = self.recording_job = None
        self.recording_session = self.recording_poll = self.wager_timer = None
        self.audit141 = None
        self.closing = False
        self.recording_started = None
        self.stop267 = self.stop_reason267 = None
        self.last_notice = ""
        if self.desktop and getattr(args, "live_engine", "g54") == "g54":
            from ..live_g54 import LiveG54, LivePrefix

            if getattr(args, "ldplayer_training", False):
                self.g54, self.bundle_status = training_engine(args)
            else:
                self.g54 = LiveG54(DEFAULT_HISTORY, args.blinds, args.game, getattr(args, "g54_bundle", None))
            self.g54_prefix = LivePrefix(self.g54.blinds[0])
        elif self.desktop:
            from poker_assistant import DecisionSession, RECORDER, Reader

            mode = "鱿鱼局" if args.game == "classic-squid" else "普通局"
            self.desktop_decision = DecisionSession(Reader(RECORDER, mode, tuple(map(int, args.blinds.split("/")))))
        self.args = args
        self.scenario = scenario
        self.source_hash = source_hash
        self.latency = latency80.buffer(getattr(args,"benchmark",None))
        self.latency_stream = None
        self.training_window = self.training_request = None
        self.tracker = StateTracker(require_table_id=not self.desktop, game=getattr(args, "game", None),
                                    panel_folds=self.desktop and self.g54 is not None,
                                    ante=int(args.blinds.split("/")[0]) if self.desktop else None)
        if self.desktop and args.game == "classic-squid":
            from .dynamic164 import Dynamic164
            self.tracker.dynamic164 = Dynamic164(int(args.blinds.split("/")[1]), panel_names=True)
        self.observed_route = ObservedRoute()
        self.confirmed_readings = ()
        self.range_cache = (None, ())
        self.history_cache = {}
        self.frames = source_frames(args)
        self.async_vision = bool(self.desktop and not args.demo)
        self.reader90 = None
        self.fast_clear_seq = -1
        self.freeze_gap_seq = -1
        self.freeze92 = None
        self.capture_worker = self.capture_stats = self.capture_last_ns = None
        self.recording_health = None
        self.capture_integrity = None
        self.capture_expired = 0
        self.archive = ArchiveQueue(archive) if archive is not None else None
        self.playing = False
        self.done = False
        self.play_callback = None
        self.vision = None
        if not args.demo:
            reader = LegacyVision
            if getattr(args, "replay_cues", False):
                from ..replay_cues import ReplayVision
                reader = ReplayVision
            self.vision = reader(args.layout, args.templates, args.tesseract, getattr(args, "content_rect", None),
                                 read_table_id=not self.desktop,
                                 **({"nickname_ocr": True} if self.desktop or self.archive is not None else {}))
        self.active = 0
        self.expiry_timer = self.readings_started = None
        self.latest = None
        self.review_input = None
        self.identities = SeatIdentities(HistoryDirectory(getattr(args, "identity_db", None)),
                                         lock_until_restart=self.desktop, panel_names=self.desktop)
        from ..live_panel_version import LIVE_PANEL_VERSION

        window = f"模拟下注面板 | 版本 {LIVE_PANEL_VERSION}" if self.desktop else "Offline review"
        root.title("Poker AI Pro | " + window)
        root.geometry("1180x920")
        root.minsize(920, 700)
        shell = ttk.Frame(root, padding=(10,6) if self.desktop else 16)
        shell.pack(fill="both", expand=True)
        top = ttk.Frame(shell)
        top.pack(fill="x", pady=(0, 3 if self.desktop else 12))
        self.header = ttk.Label(top, text="模拟下注面板" if self.desktop else "Offline review  /  模拟下注建议已关闭", font=("Segoe UI", 16, "bold"))
        self.header.pack(side="left")
        if self.desktop:
            label = "模拟下注建议"
            if self.g54 is not None and self.g54.strategy is None:
                label += "已关闭"
            if getattr(args,"ldplayer_training",False):
                from .training_capture import TrainingAdvice, WAITING
                self.training_advice = TrainingAdvice()
                label = "内部模拟训练 · 手动操作"
                line = ttk.Frame(shell)
                line.pack(fill="x")
                self.advice_grade212 = ttk.Label(line, font=("Microsoft YaHei UI",9,"bold"))
                self.advice_grade212.pack(side="left",padx=(0,10))
                grade212.show(self.advice_grade212, grade212.classify(None))
                self.bundle_line212 = ttk.Label(line, text="理论基线 1.0 · 精确策略按本手匹配 · 策略包状态 · "+self.bundle_status,
                                                wraplength=920)
                self.bundle_line212.pack(side="left",fill="x",expand=True)
                self.training_text = ttk.Label(shell,text=WAITING,wraplength=1070,justify="left",
                                                font=("Microsoft YaHei UI",9,"bold"),foreground="#075953")
                self.training_text.pack(fill="x",pady=(1,4))
                shell.bind("<Configure>",self.resize_advice,add="+")
            ttk.Label(top, text=label).pack(side="left", padx=(12, 0))
        if not self.desktop:
            ttk.Button(top, text="Next frame", command=self.next_frame).pack(side="right")
        self.play_button = ttk.Button(top, text="播放", command=self.toggle_play)
        self.play_button.pack(side="right", padx=(0, 8))
        if self.desktop:
            self.wait_button267 = ttk.Button(top, text="录至本手结算", width=13, state="disabled",
                                             command=self.request_stop267)
            self.wait_button267.pack(side="right", padx=(0, 6))
            self.opponent_text=ttk.Label(top,text="",font=("Microsoft YaHei UI",12,"bold"),
                                         foreground="#9D4105",anchor="center")
            self.opponent_text.pack(side="right",fill="x",expand=True,padx=8)
        self.squid_bar = None
        if self.desktop and hasattr(self.tracker, "dynamic164"):
            from .squid_ui166 import SquidBar
            self.squid_bar = SquidBar(self, shell)
        seat_order = CLOCKWISE_SEATS if self.desktop else tuple(range(1, 10))
        self.readouts = TableReadouts(shell, self.correct_player, seat_order=seat_order,
                                     position_ante=int(args.blinds.split("/")[0]) if self.desktop else None)
        if self.desktop:
            # Never feed display-only observations back to the decision ledger.
            self.seat_positions215 = HandPositions(int(args.blinds.split("/")[0]))
            self.seat_state215 = DisplayState()
        if self.async_vision:
            self.enable187()
        if self.desktop:
            ttk.Style(root).configure("Seat82.TButton",padding=(2,0))
            for button in self.readouts.buttons:
                button.configure(style="Seat82.TButton")
            self.readouts.frame.pack_configure(pady=(0,4))
        # Reserve the log and capture controls before giving spare height to the preview.
        bottom=ttk.Frame(shell)
        bottom.pack(side="bottom",fill="x",pady=(3,0))
        self.footer = ttk.Label(bottom, text="将面板移到采集区域外，再点播放" if self.desktop else "Waiting for a local frame",
                                anchor="w",width=1)
        self.footer.pack(fill="x")
        bar=ttk.Frame(bottom)
        bar.pack(fill="x")
        self.archive_status = ttk.Label(bar, text="未录制" if self.desktop else "",anchor="w")
        if self.desktop:
            self.retry_button=ttk.Button(bar,text="重试归档",state="disabled",command=self.retry_recording)
            self.retry_button.pack(side="right",padx=(5,0))
            self.detail_button=ttk.Button(bar,text="录制详情",command=self.show_recording_details)
            self.detail_button.pack(side="right",padx=(5,0))
            self.recording_path=tk.StringVar(master=root,value="")
            self.path_box=ttk.Entry(bar,textvariable=self.recording_path,state="readonly",width=32)
            self.path_box.pack(side="right",padx=(6,0))
        self.archive_status.pack(side="left",fill="x",expand=True)
        self.stage = ttk.Frame(shell)
        self.stage.pack(fill="both", expand=True)
        preview_slot = ttk.Frame(self.stage, width=260, height=510)
        preview_slot.pack(side="left", padx=(0, 14))
        preview_slot.pack_propagate(False)
        self.preview = ttk.Label(preview_slot, anchor="center")
        self.preview.pack(fill="both", expand=True)
        notebook = ttk.Notebook(self.stage)
        notebook.pack(side="right", fill="both", expand=True)
        self.tabs = {}
        pages = [("status", "画面与下注"), ("evidence", "读数依据"),
                 ("ledger", "本手账本"), ("analysis", "候选动作 EV")]
        if self.training_advice:
            pages.append(("profiles77", "策略依据"))
        for key, label in pages:
            tab = ttk.Frame(notebook)
            notebook.add(tab, text="计算依据" if self.training_advice and key=="analysis" else label)
            if key=="profiles77":
                from .recheck150 import install
                install(self,tab)
                ttk.Label(tab, text=grade212.MODEL_NOTE, wraplength=510).pack(fill="x",padx=8)
            body = tk.Text(tab, wrap="word", padx=10, pady=8, font=("Consolas", 10))
            scroll = ttk.Scrollbar(tab, orient="vertical", command=body.yview)
            body.configure(yscrollcommand=scroll.set, state="disabled")
            scroll.pack(side="right", fill="y")
            body.pack(fill="both", expand=True)
            self.tabs[key] = body
        self.refresh_profiles()
        root.protocol("WM_DELETE_WINDOW", self.close)
        if self.squid_bar:
            # Resolve the additional row's layout before the first advice
            # frame starts its expiry clock.
            root.update_idletasks()
        if self.archive:
            self.poll_archive()

    def poll_archive(self):
        self.archive.collect()
        events = self.archive.archive.events
        if self.archive.errors:
            self.archive_status.configure(text="归档错误 · "+self.archive.errors[-1])
        elif self.archive.import_result is not None:
            result = self.archive.import_result
            self.archive_status.configure(text=f"归档完成 · 正式库新增 {result['inserted']} · 跳过 {result['skipped']} · 待定 {self.archive.pending_count}")
        elif events:
            event = events[-1]
            status = {"verified": "完整", "pending": "待定", "excluded": "排除"}[event["status"]]
            self.archive_status.configure(text=f"归档 #{event['id']} · {status} · {event['result']}")
        if not self.archive.closed:
            self.root.after(200, self.poll_archive)

    def resize_advice(self,event):
        width=max(180,event.width-26)
        if getattr(self,"advice_width",None)!=width:
            self.training_text.configure(wraplength=width)
            if hasattr(self, "bundle_line212"):
                self.bundle_line212.configure(wraplength=max(120,width-155))
            self.advice_width=width

    def clear_wager(self):
        if getattr(self,"wager_timer",None) is not None:
            self.root.after_cancel(self.wager_timer)
            self.wager_timer=None
        if hasattr(self,"opponent_text") and self.opponent_text.cget("text"):
            self.opponent_text.configure(text="")

    def show_opponent(self,payload):
        text=desktop82.opponent_wager(payload,self.observed_route,self.training_result,self.readouts.seat_order)
        if self.wager_timer is not None:
            self.root.after_cancel(self.wager_timer)
            self.wager_timer=None
        if text!=self.opponent_text.cget("text"):
            self.opponent_text.configure(text=text)
        if text:
            self.wager_timer=self.root.after(self.live_delay(),self.clear_wager)

    def show_recording_details(self):
        previous=getattr(self,"recording_dialog",None)
        if previous is not None and previous.winfo_exists():
            previous.destroy()
        dialog=self.recording_dialog=tk.Toplevel(self.root)
        dialog.title("录制与归档详情")
        dialog.transient(self.root)
        from . import quality156
        quality156.install(self,dialog)
        body=tk.Text(dialog,width=78,height=15,padx=10,pady=10,wrap="word")
        scroll=ttk.Scrollbar(dialog,orient="vertical",command=body.yview)
        body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        body.pack(fill="both",expand=True)
        lines=[self.archive_status.cget("text"),"录像路径",self.recording_path.get() or "尚未开始录制"]
        stream = getattr(self,"continuous176",None)
        if stream:
            lines.extend([stream.summary(),str(stream.movie),"独立时间轴按采集时刻核对，读取队列丢弃数不等同于录像缺帧数。"])
        status=self.hand_audit_status()
        if status:
            lines.extend([status["summary"],status["error"] or "",status["directory"]])
        session=self.recording_session
        if session:
            lines.extend(["",session.summary(),session.error])
            report185=getattr(session,"session185",None)
            if report185:
                lines.extend(["中文逐手报告",report185["summary"]])
                if report185.get("path"):
                    lines.append(report185["path"])
            report=getattr(session,"hands178",None)
            if report:
                from .hands178 import summary
                lines.extend([summary(report),"手牌分组仅用于复核，原片段与入库核验独立保留。",report["path"]])
            review=getattr(session,"review182",None)
            if review and review["status"]=="completed":
                lines.extend([f"二次复核 {review['scanned']} 帧 · 辅助核验候选 {review['verified']} · "
                              f"未覆盖 {review['deferred']} 组", review["path"]])
            elif review and review["status"]=="failed":
                lines.append("二次复核异常 · "+review["error"])
        lines.extend(["",self.footer.cget("text"),self.last_notice])
        stats = getattr(self,"capture_stats",None)
        if stats:
            lines.append(f"后台采集 · {stats['backend']} · 抓取 {stats['captured']} · 队列丢弃 {stats['dropped']}"
                         f" · 过期跳过 {stats['expired']} · 空画面 {stats['empty']}")
            if stats.get("fast_scans") is not None:
                lines.append(f"快速检测 {stats['fast_scans']} 帧 · 金额可核 {stats['fast_valid']} 帧 · 撤旧信号 {stats['fast_clears']} 次")
                if stats.get("fast_hz") is not None:
                    lines.append(f"快速检测 {stats['fast_hz']:.1f} 帧/秒 · 金额可核 {stats['fast_valid_hz']:.1f} 帧/秒，未计作完整读图")
            if "freeze_events" in stats:
                lines.append(f"画面停更风险 {stats['freeze_events']} 次 · 暂停建议 {stats['blocked_frames']} 帧"
                             f" · 检测到新画面 {stats['recovered_events']} 次")
                lines.append("长时间完全静止也可能是正常等待，录像继续，待新证据核对后再给建议。")
            if stats.get("fallback_reason"):
                lines.append("采集回退 · "+stats["fallback_reason"])
        monitor = getattr(self, "capture_integrity", None)
        health = getattr(self, "recording_health", None)
        if health:
            lines.extend(["", health.summary(monitor)])
        if monitor:
            lines.extend(["", monitor.summary()])
            if monitor.last:
                lines.append(integrity87.describe(monitor.last))
        if self.latency_stream is not None:
            stream=self.latency_stream
            lines.append(f"时延日志 · 跳过 {stream.dropped} · 写入失败 {stream.failed} · {stream.error or ''}")
        body.insert("1.0","\n".join(lines))
        body.configure(state="disabled")

    def hand_audit_status(self):
        audit = getattr(self,"audit141",None)
        return audit.snapshot() if audit else {}

    def request_stop267(self):
        watch = getattr(self, "stop267", None)
        if (watch is None or watch.pending or not self.playing or self.closing
                or self.recording is None or self.recording_job is not None):
            return
        reason = watch.request(perf_counter_ns())
        if reason:
            self.stop_reason267 = reason
            self.toggle_play()
            return
        self.wait_button267.configure(text="等待本手结算", state="disabled")
        self.recording_status()

    def recording_status(self):
        elapsed=desktop82.duration(perf_counter_ns()-self.recording_started)
        text=f"录制中 · {elapsed} · 已录制 {self.recording.count} 帧"
        stats = getattr(self,"capture_stats",None)
        if stats:
            text+=f" · {stats['backend']} · 丢弃 {stats['dropped']} · 过期 {stats['expired']}"
        stream = getattr(self,"continuous176",None)
        if stream and (stream.error or stream.dropped):
            text+=" · 独立录像有缺口，详见录制详情"
        status = self.hand_audit_status()
        if status:
            text+=" · "+status["summary"]
        if self.last_notice:
            text+=" · 日志异常，详见录制详情"
        watch = getattr(self, "stop267", None)
        if watch and watch.pending:
            remaining = max(0, math.ceil((watch.deadline-perf_counter_ns())/1e9))
            text = f"等待本手结算 · 最多再等 {remaining} 秒 · 可立即停止 · " + text
        self.archive_status.configure(text=text)
        return elapsed

    def finish_recording(self):
        if getattr(self, "stop267", None):
            self.stop267.cancel()
            self.stop267 = None
        if getattr(self, "wait_button267", None):
            self.wait_button267.configure(text="录至本手结算", state="disabled")
        self.stop_capture()
        if self.recording is None:
            return
        stream = getattr(self,"continuous176",None)
        if stream:
            stream.stop()
        recording,self.recording=self.recording,None
        elapsed=desktop82.duration(perf_counter_ns()-self.recording_started)
        health = getattr(self, "recording_health", None)
        if health:
            health.finish(getattr(self, "capture_integrity", None))
        self.recording_session=desktop82.Session(recording.video,recording.count,elapsed)
        self.start_archive(recording)

    def start_archive(self,recording):
        session=self.recording_session
        session.error=""
        session.note(dict(stage="closing" if recording is not None else "validating",processed=0,total=session.count))
        self.play_button.configure(state="disabled")
        self.retry_button.configure(state="disabled")
        self.recording_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="archive82")
        self.recording_job=self.recording_worker.submit(
            health88.archive_session,session,recording,DEFAULT_REPLAY_DB,DEFAULT_HISTORY,
            getattr(self, "recording_health", None))
        self.recording_worker.shutdown(wait=False)
        self.poll_recording()

    def retry_recording(self):
        session=self.recording_session
        if (not self.closing and not self.playing and self.recording is None and self.recording_job is None
                and session and session.sealed and session.error):
            self.start_archive(None)

    def poll_recording(self):
        self.recording_poll=None
        if self.recording_job is None:
            return
        session=self.recording_session
        if not self.recording_job.done():
            suffix=" · 完成后退出" if self.closing else ""
            self.archive_status.configure(text=session.summary()+suffix)
            self.recording_poll=self.root.after(200,self.poll_recording)
            return
        try:
            result=self.recording_job.result()
            session.hands178=result.get("hands178") if result else None
            session.review182=result.get("review182") if result else None
            session.session185=result.get("session185") if result else None
            if session.session185 and result.get("reused") and not session.session185.get("coverage263"):
                session.session185=dict(session.session185,summary="复用上次报告，本次新增 0 手")
            text=(f"归档完成 · {session.elapsed} · {result['archived']} 段 · 新增 {result['inserted']} · "
                  f"跳过 {result['skipped']}" if result is not None else "未采集到画面")
            if result and result.get("reconciliation145"):
                balance=result["reconciliation145"]
                live=self.hand_audit_status()
                text=(f"录像对账 · 实时新增 {live.get('inserted',0)} · 录像补入 {result['inserted']} · "
                      f"一致 {balance['confirmed']} · 冲突 {balance['conflicts']} · "
                      f"未匹配 {balance['unmatched']} · 阻止 {balance['blocked']}")
            if session.hands178:
                from .hands178 import summary
                text=summary(session.hands178)+" · "+text
            if session.session185:
                if session.session185["status"]=="completed":
                    text=session.session185["summary"]+" · 详见录制详情"
                else:
                    text+=" · 中文报告未保存"
            if session.review182 and session.review182["status"]=="failed":
                text="二次复核异常，详见录制详情 · "+text
        except Exception as exc:
            session.error=f"{type(exc).__name__} · {exc}"
            self.closing=False
            text="归档失败，可重试" if session.sealed else "录像封存失败，已停用归档"
            text+=" · "+desktop82.explain(exc)
            if session.sealed:
                self.retry_button.configure(state="normal")
        stream = getattr(self,"continuous176",None)
        if stream and (stream.error or stream.dropped):
            text += " · 独立录像有缺口，详见录制详情"
        if getattr(getattr(self, "recording_health", None), "error", None):
            text += " · 耗时汇总未保存，详见录制详情"
        self.archive_status.configure(text=text)
        self.recording_job=self.recording_worker=None
        self.play_button.configure(state="normal")
        if self.closing:
            self.destroy_panel()

    def toggle_play(self):
        if self.done or self.closing or self.recording_job is not None:
            return
        if self.desktop and not self.playing:
            from .live_recording import LiveRecording

            try:
                self.recording = LiveRecording(DEFAULT_HISTORY.parent / "live_recordings")
            except Exception as exc:
                self.last_notice=f"无法开始录制 · {type(exc).__name__} · {exc}"
                self.archive_status.configure(text="无法开始录制 · "+desktop82.explain(exc))
                return
            self.audit141=None
            if not self.args.demo and not getattr(self.args,"no_archive",False):
                from .audit141 import Audit
                try:
                    self.audit141=Audit(self.recording.video,DEFAULT_HISTORY,self.args.game,self.args.blinds)
                    self.recording.audit141=self.audit141
                except Exception as error:
                    self.archive_status.configure(text="逐手审核未启动 · "+desktop82.explain(error))
            self.recording_session=None
            self._attempt138 = 0
            self._recheck138 = False
            self.recording_health = None if self.args.demo else health88.RecordingHealth()
            self.capture_stats = self.capture_last_ns = None
            self.capture_integrity = None
            self.capture_expired = 0
            self.last_notice=""
            self.retry_button.configure(state="disabled")
            self.recording_started=perf_counter_ns()
            self.stop_reason267 = None
            self.stop267 = Stop267()
            if getattr(self, "wait_button267", None):
                self.wait_button267.configure(text="录至本手结算", state="normal")
            self.continuous176 = None
            if not self.args.demo:
                from .continuous176 import Continuous
                try:
                    self.continuous176 = Continuous(self.recording.video)
                    self.recording.continuous176 = self.continuous176
                except Exception as exc:
                    self.last_notice = f"独立录像未启动 · {exc}"
            self.recording_path.set(str(self.recording.video))
            self.path_box.xview_moveto(1)
            self.recording_status()
        self.playing = not self.playing
        if self.desktop and not self.playing:
            self.clear(getattr(self,"stop_reason267",None) or "已暂停采集",preview=True)
            self.finish_recording()
        self.play_button.configure(text=("立即停止" if self.desktop else "暂停") if self.playing else "播放")
        if self.playing:
            try:
                if self.desktop and getattr(self.identities,"panel_names",False) is True:
                    self.identities.start_playback(resume=True)
                else:
                    self.identities.start_playback()
                if self.desktop:
                    self.identities.directory.reload()
                    self.observed_route=ObservedRoute()
                    self.tracker.invalidate("new_capture")
                    self._reset_seats215()
                    if getattr(self.tracker, "dynamic164", None) is not None:
                        self.tracker.dynamic164.reset()
                    if self.g54:
                        self.g54_prefix.__init__(self.g54.blinds[0])
                        self.g54.reset_profiles()
                        self.g54_input = None
                    elif self.desktop_decision:
                        self.desktop_decision.reader.set_lineup({})
                if (self.desktop or self.archive is not None) and self.vision is not None:
                    self.vision.nickname_seats = (self.identities.unlocked260()
                        if self.desktop and getattr(self.identities,"panel_names",False) is True
                        else set(range(1,10)))
                self.play_callback = self.root.after_idle(self._tick267())
            except Exception as exc:
                if not self.desktop:
                    raise
                self.last_notice=f"初始化失败 · {type(exc).__name__} · {exc}"
                self.playing=False
                self.play_button.configure(text="播放")
                self.clear("初始化失败 · "+desktop82.explain(exc),preview=True)
                self.finish_recording()
        elif self.play_callback is not None:
            self.root.after_cancel(self.play_callback)
            self.play_callback = None

    def stop_capture(self):
        # End of session (including capture restart), not a transient read gap.
        self._canonical197 = None
        if getattr(self, "_display187", None):
            self._display187.reset()
        if getattr(self, "readouts", None) is not None and self.desktop:
            self.readouts.update({}, lambda _: False)
        if getattr(self, "reader90", None) is not None:
            self.reader90.close()
            self.reader90 = None
        self.fast_clear_seq = -1
        self.freeze_gap_seq = -1
        self.freeze92 = None
        self._cancel186()
        self._seq186 = self._visible186 = self._settle186 = None
        self._masked186 = False
        worker = getattr(self,"capture_worker",None)
        if worker is not None:
            self.capture_worker = None
            worker.close()
            self.capture_stats = dict(worker.stats(),expired=self.capture_expired)

    def poll_capture(self):
        """Return only fresh, owned frames. Empty polls do not advance any timer."""
        if self.capture_worker is None:
            from .capture84 import DesktopCapture
            region = ldplayer_region if self.args.ldplayer else lambda:tuple(self.args.desktop)
            self.capture_worker = DesktopCapture(region,backend=getattr(self.args,"capture_backend","mss"),
                                                 interval_ms=100,capacity=1,
                                                 fast_scan=getattr(self, "async_vision", False),
                                                 continuous=getattr(self,"continuous176",None))
            self.capture_worker.start()
            self.capture_integrity = None
        if getattr(self, "capture_integrity", None) is None:
            ttl = getattr(self.tracker, "ttl_ns", None)
            self.capture_integrity = integrity87.Monitor(ttl if type(ttl) is int else LIVE_FRAME_NS)
        worker = self.capture_worker
        item = worker.poll()
        if item is None:
            return None
        index,stamp,image,source,basis = item
        try:
            timing = worker.last_timing
            if (stamp!=timing["capture_ns"] or
                    not stamp<=timing["snapshot_ns"]<=timing["ready_ns"]<=timing["polled_ns"]):
                self.capture_integrity.reject(timing, clock_error="采集与队列时基不一致")
                if self.g54:
                    self.g54_prefix.mark_gap("采集与队列时基不一致")
                raise ValueError("采集与队列时基不一致")
            if (timing["polled_ns"]-stamp>=LIVE_FRAME_NS or
                    self.capture_last_ns is not None and stamp<=self.capture_last_ns):
                reversed_time = self.capture_last_ns is not None and stamp <= self.capture_last_ns
                problem = "采集时间倒序或重复" if reversed_time else None
                self.capture_integrity.reject(timing, clock_error=problem)
                if problem and self.g54:
                    self.g54_prefix.mark_gap(problem)
                    self.clear_training()
                    self.g54_input = self.review_input = None
                self.capture_expired += 1
                image.close()
                self.capture_stats = dict(worker.stats(),expired=self.capture_expired)
                return None
            self.capture_last_ns = stamp
            self.capture_stats = dict(worker.stats(),expired=self.capture_expired)
            # The recording, its evidence and every decision log share one
            # contiguous index. The raw capture sequence remains in timing.
            if self.recording is not None:
                index = self.recording.count
            return (index,stamp,image,source,basis),timing
        except Exception:
            image.close()
            raise

    def pending_reason92(self):
        signal = getattr(self, "freeze92", None)
        if signal and signal["blocked"]:
            if signal["status"] == "recovering":
                return "画面已变化，等待再次更新后复核 · 录像继续"
            if signal["status"] == "invalid":
                return "采集时间异常，暂停建议并等待新画面 · 录像继续"
            return "画面持续静止，可能在等待或停更 · 暂停建议，录像继续"
        return "画面变化，正在重新核对"

    def freeze_stale92(self, capture):
        if capture and capture.get("scan_evidence_only"):
            return True
        check = getattr(getattr(self,"capture_worker",None),"evidence_only",None)
        if capture and check and check(capture["seq"]) is True:
            return True
        # A completed OCR job may precede a freeze which came and went
        # while it was running. Do not let it recreate the old hand.
        if not capture or not getattr(self, "async_vision", False):
            return False
        signal = getattr(self, "freeze92", None)
        return bool((signal and signal["blocked"]) or capture.get("freeze92", {}).get("blocked")
                    or capture["seq"] < getattr(self, "freeze_gap_seq", -1))

    def enable187(self):
        if self.desktop and isinstance(self.identities, SeatIdentities):
            self.readouts.editor198 = self.can_correct198
        self._display187 = DisplayClock(self.root, self.readouts, lambda: perf_counter_ns())

    def _withdraw187(self, reason, hold, *, direct_mask=None):
        # Clear the active evidence first. A grey readout can never provide
        # a decision, a correction target, an input to the ledger or a new TTL.
        self.g54_input = None
        self.clear(reason, preview=True, readouts=False)
        if direct_mask is not None:
            self._display187.revoke_direct(*direct_mask)
        else:
            self._display187.independent = None
            self.readouts.hold187(**hold)
        self._display187.poll()
        self._empty186 = reason
        if getattr(self, "squid_bar", None):
            self.squid_bar.refresh(False)
        self._write_tabs({"status": {"reason":reason, "live_advice":False}})

    def before187(self, observation, state, isolated):
        visible = getattr(self, "_visible186", None)
        display = getattr(self, "_display187", None)
        hard, hold = False, None
        if display:
            hard, hold = display.observe(observation, state, self.identities, isolated)
        invalid = visible and (isolated or (self._masked186 and not visible.matches(observation,state))
                                or getattr(self.identities, "changed_seats", None)
                                or getattr(self.identities, "room_changed", False))
        if hard or invalid and hold is None:
            self.clear(self.pending_reason92(), preview=True)
            self._settle186 = 0
        elif hold is not None and (invalid or any(hold.values())):
            self._withdraw187(self.pending_reason92(), hold)

    def check_fast90(self):
        """Invalidate older displays, even when a later frame has replaced the signal."""
        if not getattr(self, "async_vision", False) or self.capture_worker is None:
            return
        notice = self.capture_worker.latest_notice()
        if notice is None:
            return
        previous_seq = getattr(self, "_seq186", None)
        self._seq186 = notice.get("seq")
        signal = notice.get("freeze92")
        previous = getattr(self, "freeze92", None)
        gap = changed = False
        if signal:
            self.freeze92 = signal
            gap = signal["gap_seq"] > getattr(self, "freeze_gap_seq", -1)
            changed = ((signal["blocked"] or previous and previous["blocked"])
                       and (not previous or previous["status"] != signal["status"]))
            if gap:
                self.freeze_gap_seq = signal["gap_seq"]
                self.tracker.invalidate("freeze92")
                self.observed_route = ObservedRoute()
                self.confirmed_readings = ()
                self.decision_hand = None
                self.training_result = None
                if self.g54:
                    self.g54_prefix.mark_gap("画面长时间未更新，无法跨间隔还原行动")
                    self.g54.reset_profiles()
        if not (gap or changed or notice["last_clear_seq"] > self.fast_clear_seq):
            return
        previous_clear = self.fast_clear_seq
        self.fast_clear_seq = max(self.fast_clear_seq, notice["last_clear_seq"])
        reason = self.pending_reason92()
        visible = getattr(self, "_visible186", None)
        seats = None
        if visible and not gap and not changed and hasattr(self.readouts,"revoke186"):
            if getattr(self, "_display187", None):
                from .control187 import localized198
                mask = localized198(visible, notice, previous_seq, perf_counter_ns())
            else:
                mask = visible.affected(notice,previous_seq,perf_counter_ns())
            if mask and (not mask[1] or hasattr(self.readouts,"hide_board186")):
                seats, hide_board, hide_pot = mask
        display = getattr(self, "_display187", None)
        if display and seats is None and not gap and not changed:
            # Delayed clear events at or before an independently rendered
            # frame were already superseded by that frame's own pixels.
            token = display.independent
            if token and notice["last_clear_seq"] <= token.seq and perf_counter_ns() < token.until:
                return
            hold = fast_hold(notice, previous_clear, perf_counter_ns())
            if hold is not None:
                mask = None if any(hold.values()) else display.mask198(notice, perf_counter_ns())
                if mask is not None:
                    visible = display.token198
                    seats, hide_board, hide_pot = mask
                else:
                    direct = None if hold["candidate"] else display.direct_mask(notice, hold["street"])
                    self._withdraw187(reason, hold, direct_mask=direct)
                    return
        if display or gap or changed or visible or any(getattr(self, key, None) is not None
                                 for key in ("latest", "review_input", "training_frame")):
            self.g54_input = None
            self.clear(reason, preview=True, readouts=seats is None)
            if seats is not None:
                # Only an already displayed cell may survive. No action, reference,
                # correction, recommendation or tab can reuse the superseded input.
                self._visible186, self._masked186 = visible, True
                self.readouts.revoke186(seats,hide_pot=hide_pot)
                if hide_board:
                    self.readouts.hide_board186()
                if getattr(self, "squid_bar", None):
                    self.squid_bar.refresh(False)
                self._write_tabs({"status": {"reason":reason,"live_advice":False}})
                self._expire_mask186(visible)
                if display:
                    display.poll()
        # The first complete table after a full interruption gets one short
        # display-only guard. More invalidations cancel it, never renew evidence.
        if not getattr(self,"_masked186",False):
            self._settle186 = 0

    def _expire_mask186(self, visible):
        if getattr(self,"_visible186",None) is not visible or not self._masked186:
            return
        delay = visible.until - perf_counter_ns()
        if delay <= 0:
            self._visible186 = None
            self._masked186 = False
            self.expiry_timer = None
            self.write({"status":{"reason":"expired_or_stale_frame","live_advice":False}})
            self._settle186 = 0
        else:
            self.expiry_timer = self.root.after(math.ceil(delay/1e6),self._expire_mask186,visible)

    def _cancel186(self):
        if getattr(self,"_timer186",None) is not None:
            self.root.after_cancel(self._timer186)
            self._timer186 = None
        self._ticket186 = None

    def _restore186(self, ticket, payload, visible):
        if ticket is not getattr(self,"_ticket186",None):
            return
        self._timer186 = None
        try:
            self.check_fast90()
        except CaptureError:
            self.clear("采集中断，等待重启", preview=True)
            return
        if (ticket is not self._ticket186 or not self.playing or self.latest is not payload
                or visible.seq < self.fast_clear_seq or self.freeze_stale92({"seq":visible.seq})
                or perf_counter_ns() >= visible.until):
            return
        self._ticket186 = self._settle186 = None
        self._visible186 = visible
        self._write_readouts(payload)

    def _superseded186(self, capture):
        # check_fast90 normally already revoked the previous display. Never
        # erase the unaffected cells again just because the OCR job returned.
        if getattr(self,"_masked186",False) and not self.freeze_stale92(capture):
            return
        reason = self.pending_reason92()
        if (getattr(self,"_empty186",None) != reason or self.latest is not None
                or self.training_frame is not None or getattr(self,"_ticket186",None)):
            self.clear(reason,preview=True)
        self._settle186 = 0

    def advanced90(self):
        """Tk polls a single in-flight recognition. The camera owns its newest pending frame."""
        from .reader90 import Reader90

        if self.reader90 is None:
            self.reader90 = Reader90(self.vision).start()
        self.check_fast90()
        if self.reader90.busy:
            return self.reader90.poll()
        polled = self.poll_capture()
        if polled is not None:
            item, timing = polled
            try:
                canvas = self.capture_worker.take_canonical()
                self.check_fast90()
            except Exception:
                item[2].close()
                raise
            self.reader90.submit(item, timing, canvas)
            # Reader90 accepts one job at a time. Match the exact frame object
            # and its timestamp before borrowing the already normalized image.
            self._canonical197 = (item[2], item[1], canvas)
        return None

    def training_fresh90(self):
        try:
            self.check_fast90()
        except CaptureError:
            self.clear_training("capture_error")
            return False
        return self.training_frame is not None

    def superseded90(self, capture):
        if not capture or not getattr(self, "async_vision", False):
            return False
        self.check_fast90()
        return self.freeze_stale92(capture) or capture["seq"] < self.fast_clear_seq

    def live_delay(self):
        captured = getattr(self,"capture_last_ns",None)
        if captured is None:
            return 2000
        return max(0,math.ceil((captured+LIVE_FRAME_NS-perf_counter_ns())/1_000_000))

    def _tick267(self):
        """A late Tk callback cannot advance or cancel a newer recording."""
        watch = getattr(self, "stop267", None)
        if watch is None:
            return self.play_next
        def tick():
            if self.stop267 is watch and self.playing and not self.closing:
                self.play_next()
        return tick

    def play_next(self):
        self.play_callback = None
        if not self.playing:
            return
        watch = getattr(self, "stop267", None)
        if watch and watch.pending:
            self.stop_reason267 = watch.poll(perf_counter_ns())
            if self.stop_reason267:
                self.toggle_play()
                return
        try:
            advanced=self.advance()
        except Exception as exc:
            if not self.desktop:
                raise
            self.tracker.invalidate("capture_failed")
            self.last_notice=f"采集异常 · {type(exc).__name__} · {exc}"
            self.clear("采集异常 · "+desktop82.explain(exc),preview=True)
            self.frames=source_frames(self.args)
            self.failed=True
            advanced=False
        if watch is not getattr(self, "stop267", None):
            return
        if getattr(self, "stop_reason267", None):
            self.toggle_play()
        elif advanced is None:
            self.play_callback = self.root.after(self.__dict__.pop("_delay138",15),self._tick267())
        elif advanced:
            self.play_callback = self.root.after(1 if self.desktop else 25,self._tick267())
        else:
            self.playing = False
            self.play_button.configure(text="播放")
            if self.desktop:
                self.finish_recording()

    def next_frame(self):
        if self.playing:
            self.toggle_play()
        if not self.done:
            self.advance()

    def write(self, payload, *, capture=None, deadline=None):
        self._cancel186()
        visible = None
        if capture and getattr(self,"async_vision",False) and deadline:
            visible = Visible.from_frame(capture,payload,deadline)
        self._visible186, self._masked186 = visible, False
        self._empty186 = None
        settle = getattr(self,"_settle186",None)
        if visible and settle is not None and not self.confirmed_readings and not getattr(self, "_display187", None):
            now = perf_counter_ns()
            if not settle:
                self._settle186 = settle = now + SETTLE_NS
            if now < settle:
                # The table was already fully withdrawn. Only re-population
                # is delayed. Advice, wagers and logging stay on the direct path.
                self._visible186 = None
                ticket = self._ticket186 = object()
                self._timer186 = self.root.after(math.ceil((settle-now)/1e6),
                                                 self._restore186,ticket,payload,visible)
                self._write_tabs(payload)
                return
        self._settle186 = None
        self._write_readouts(payload)
        display = getattr(self, "_display187", None)
        if display:
            display.remember_direct(capture, payload.get("table_readings") or {})
        self._write_tabs(payload)

    def _reset_seats215(self):
        if hasattr(self, "seat_positions215"):
            self.seat_positions215.update({})
            self.seat_state215 = DisplayState()

    def _observe_seats215(self, payload, observation, state):
        view = payload.get("table_readings")
        if not view or not hasattr(self, "seat_positions215"):
            return
        if view.get("surface") == "lobby":
            self._reset_seats215()
            return
        if (view.get("surface") != "table" or not view.get("current")
                or observation.status != "ok" or not state.hand_id
                or state.status not in ("ok", "amount_unconfirmed")):
            return
        positions = self.seat_positions215.update(view)
        view["statuses215"] = self.seat_state215.update(state, positions, observation)

    def _write_readouts(self,payload):
        # Raw evidence remains available on its detail tab after expiration.
        # Never feed those amounts back to the continuously held seat values.
        stale = payload.get("status",{}).get("reason")=="expired_or_stale_frame"
        readings = {} if stale else payload.get("table_readings",{})
        # Never parse formatted labels into evidence. The live decision uses
        # the same underlying panel rows, independent of OCR confidence.
        labels = None
        if self.desktop:
            labels = self.identities.display_labels() if getattr(self, "playing", False) else ()
            result = getattr(self, "training_result", None) or {}
            if not isinstance(result, dict):
                result = {}
            if readings and getattr(self, "playing", False):
                from .readouts import display_locks218, display_locks219
                tracker = getattr(self, "tracker", None)
                readings = display_locks219(readings, getattr(tracker, "state", None))
                dynamic = getattr(tracker, "dynamic164", None)
                snap = result.get("input_snapshot") or {}
                packet = ((snap.get("replay") or {}).get("dynamic164")
                          if result.get("ledger_status") == "READY" else None)
                readings = display_locks218(readings, dynamic, packet)
            if readings.get("statuses215") and result.get("ledger_status") == "READY":
                snap = result.get("input_snapshot") or {}
                replay = snap.get("replay") or {}
                if (snap.get("state") or {}).get("evidence") == readings["frame"]:
                    statuses = self.seat_state215.adopt(replay.get("participants215") or {})
                    if statuses:
                        readings = dict(readings, statuses215=statuses)
        self.readouts.update(readings, self.identities.can_edit, None if stale else payload.get("analysis"),
                             continuous=getattr(self.identities, "playback", False),
                             confirmed=self.confirmed_readings, identity_labels=labels,
                             hide_pending=bool(self.training_advice))
        display = getattr(self, "_display187", None)
        if display:
            if readings:
                display.poll()
            else:
                display.reset()
        if getattr(self, "squid_bar", None) is not None:
            self.squid_bar.refresh(bool(readings and self.playing))

    def _write_tabs(self,payload):
        for key, body in self.tabs.items():
            if key=="profiles77":
                continue  # Bound to the current decision, not this OCR frame.
            value = display_text(key, payload)
            if self.training_advice and key == "analysis":
                value = value.replace("Offline hypotheses only", "计算依据").replace(
                    "Candidate order withheld", "建议见上方统一结果")
            if value == body.get("1.0", "end-1c"):
                continue
            body.configure(state="normal")
            body.delete("1.0", "end")
            body.insert("1.0", value)
            body.configure(state="disabled")

    def refresh_profiles(self):
        body = getattr(self, "tabs", {}).get("profiles77")
        if body is None:
            return
        value = self.training_advice.profile_text
        if getattr(self, "_profile_text", None) == value:
            return
        body.configure(state="normal")
        body.delete("1.0", "end")
        body.insert("1.0", value)
        body.yview_moveto(0)
        body.configure(state="disabled")
        self._profile_text = value
        return True

    def _audit221(self, frame, event, reason):
        jobs = getattr(self.training_advice, "jobs221", None)
        if not isinstance(frame, tuple) or len(frame) != 3 or jobs is None:
            return
        index, path, _ = frame
        if not isinstance(path, Path) or path.name != "training_advice.jsonl":
            return
        try:
            snapshot = jobs.snapshot()
            if not isinstance(snapshot, dict):
                return
            if getattr(self, "latency_stream", None) is None:
                self.latency_stream = latency80.Stream()
            self.latency_stream.submit(path.with_name("training_jobs221.jsonl"),
                                       dict(snapshot, frame=index, event=event, reason=reason,
                                            events=jobs.drain()))
        except Exception as exc:
            # Telemetry must never prevent a stale recommendation being removed.
            self.last_notice = f"训练任务日志写入失败 · {exc}"

    def _stale221(self, index, result):
        if result is not self.training_result:
            return "result_replaced"
        review = getattr(self, "review_input", None)
        if getattr(self, "_review221", review) is not review:
            return "capture_replaced"
        if not review:
            return None
        observation, state, current, _ = review
        if current != index or observation.frame_id != state.evidence:
            return "frame_changed"
        if state.hero_to_act is not True:
            return "turn_lost"
        snapshot = (result or {}).get("input_snapshot")
        if snapshot and (result.get("ledger_status") == "READY" or result.get("conservative231")):
            source = snapshot["state"]
            if state.hand_id != source.get("hand_id"):
                return "hand_changed"
            if any(getattr(state, k) != source.get(k) for k in ("evidence", "revision", "street")):
                return "state_changed"
        prior = getattr(self, "_used_names216", None)
        if prior and prior[0] == observation.frame_id:
            rows = self.identities.panel_rows216()
            if any(rows[s-1].player != player for s, player in prior[1].items()):
                return "profile_changed"
        return None

    def refresh_training(self):
        if self.training_poll is not None:
            self.root.after_cancel(self.training_poll)
            self.training_poll = None
        if self.training_frame is None:
            return
        if not self.training_fresh90():
            return
        index, path, expires = self.training_frame
        health = getattr(self, "recording_health", None)
        started = perf_counter_ns()
        if started>=expires:
            if health:
                health.advice.expire_request(getattr(self, "training_request", None))
            self.clear_training("expired")
            return
        request = getattr(self,"training_request",None)
        if request is None:
            self.training_request = request = dict(frame=index,request_ns=started)
        result = self.training_result
        reason = self._stale221(index, result)
        if reason:
            self.clear_training(reason)
            return
        was_visible = self.training_advice.rendered is not None
        text = self.training_advice.update(
            result, history_db=self.g54.history, profile_snapshot=self.g54.profile_snapshot,
            formal_enabled=self.g54.strategy is not None)
        if self.training_request is not request:
            return
        key = self.training_advice.key
        window = getattr(self,"training_window",None)
        if window is None or window.key!=key or key is None:
            self.training_window = window = latency80.Window(key,request)
        else:
            window.observe(request)
        if health:
            health.advice.bind(window)
        # A new image of the same decision cannot renew its original budget.
        origin = window.first.get("capture_ns")
        if origin is None:
            origin = window.first["request_ns"]
        turn = getattr(self, "_turn222", None)
        budget = origin+FRESH_NS
        if turn:
            budget = turn.deadline(key, budget)
        expires = min(expires,budget)
        self.training_frame = index,path,expires
        widget_start = perf_counter_ns()
        if widget_start >= expires:
            self.clear_training("expired")
            return
        if not self.training_fresh90():
            return
        basis_changed=bool(self.refresh_profiles())
        if self.training_request is not request:
            return
        reason = self._stale221(index, result)
        if not reason and self.training_advice.rendered and getattr(self, "review_input", None):
            if not self.training_advice.compatible221(
                    result, history_db=self.g54.history, profile_snapshot=self.g54.profile_snapshot,
                    formal_enabled=self.g54.strategy is not None):
                reason = "decision_changed"
        if reason:
            self.clear_training(reason)
            return
        grade = grade212.classify(self.training_advice.decision)
        grade_changed = grade212.show(getattr(self, "advice_grade212", None), grade)
        visible_text = grade212.display_text(text)
        changed = self.training_text.cget("text")!=visible_text
        if changed:
            self.training_text.configure(text=visible_text)
        if changed or basis_changed or grade_changed or (
                turn and grade["ready"] and turn.row["first_ready_ns"] is None):
            self.root.update_idletasks()
        if self.training_request is not request:
            return
        end = perf_counter_ns()
        if end >= expires:
            self.clear_training("expired")
            return
        if not self.training_fresh90():
            return
        report = window.report(self.training_advice,started,widget_start,end,changed)
        report["basis_changed"]=basis_changed
        report["grade212"] = grade
        if turn:
            status = self.training_advice.decision.get("status")
            report["display222"] = turn.record(
                self, "expired" if status=="expired" else "waiting", status, end=end, grade=grade)
            if (report["display222"].get("ready") and grade["kind"] in ("simulation","robust")
                    and hasattr(self.training_advice,"remember247")):
                review = getattr(self,"review_input",None)
                self.training_advice.remember247(result,review[0] if review else None)
        if self.training_advice.rendered:
            event = "shown" if changed else "retained"
        else:
            event = "withdrawn" if was_visible else "waiting"
        self._audit221(self.training_frame, event, self.training_advice.decision.get("status"))
        self.last_training_timing = report
        if health:
            health.advice.observe(self.training_advice.decision, report)
        try:
            self.training_advice.log_rendered(path,index,text,latency80=report)
        except OSError as exc:
            self.last_notice=f"训练建议日志写入失败 · {exc}"
            self.archive_status.configure(text=self.last_notice)
        if self.training_advice.rendered is None and self.training_advice.key is not None and (
                self.training_advice.pending or self.training_advice.decision["status"]=="waiting"):
            # Pick up a verified result promptly during the last display second.
            remaining = expires-perf_counter_ns()
            self.training_poll = self.root.after(10 if remaining<=1_000_000_000 else 35,self.refresh_training)

    def show_training_frame(self, index, path, expires, *, timing=None):
        self._review221 = getattr(self, "review_input", None)
        source = ((self.training_result or {}).get("input_snapshot") or {}).get("state") or {}
        if self._review221:
            state = self._review221[1]
            hand, street = state.hand_id, state.street
        else:
            hand, street = source.get("hand_id"), source.get("street")
        display222.begin(self, index, path, timing, hand, street)
        self.training_request = request = dict(timing or {},frame=index,request_ns=perf_counter_ns())
        if self.training_timer is not None:
            self.root.after_cancel(self.training_timer)
            self.training_timer = None
        self.training_frame = index, path, expires
        self.refresh_training()
        if self.training_frame is not None and self.training_request is request:
            delay = max(0, math.ceil((self.training_frame[2]-perf_counter_ns())/1_000_000))
            def expire_request():
                if self.training_request is request:
                    self.clear_training("expired")
            self.training_timer = self.root.after(delay, expire_request)

    def clear_training(self, reason="cleared"):
        frame = getattr(self, "training_frame", None)
        self._review221 = None
        health = getattr(self, "recording_health", None)
        if health:
            health.advice.clear()
        self.clear_wager()
        self.expire_formal()
        self.training_frame = None
        self.training_window = self.training_request = self.last_training_timing = None
        if self.training_poll is not None:
            self.root.after_cancel(self.training_poll)
            self.training_poll = None
        if self.training_timer is not None:
            self.root.after_cancel(self.training_timer)
            self.training_timer = None
        if self.training_advice:
            from .training_capture import WAITING
            self.training_advice.clear(reason)
            grade212.show(getattr(self, "advice_grade212", None), grade212.classify(None))
            self.training_result = None
            if self.training_text.cget("text") != WAITING:
                self.training_text.configure(text=WAITING)
            display222.withdraw(self, "turn_lost" if reason=="occluded247" else reason)
            self._audit221(frame, "withdrawn", reason)
            self.refresh_profiles()

    def expire_formal(self):
        if self.formal_timer is not None:
            self.root.after_cancel(self.formal_timer)
            self.formal_timer = None
            self.header.configure(text="模拟下注面板")

    def clear(self, reason, *, preview=False, readouts=True):
        self._cancel186()
        self._visible186 = self._settle186 = None
        self._masked186 = False
        self.cancel_expiry()
        self.clear_training(reason)
        self.latest = None
        self.review_input = None
        if readouts:
            self.write({"status": {"reason": reason, "live_advice": False}})
        if preview:
            self.preview.configure(image="", text="")
            self.photo = None
        self._empty186 = reason if readouts and preview else None
        self.footer.configure(text=reason)
        self.header.configure(text="模拟下注面板" if self.desktop else "Offline review  /  模拟下注建议已关闭")

    def cancel_expiry(self):
        if self.expiry_timer is not None:
            self.root.after_cancel(self.expiry_timer)
            self.expiry_timer = None

    def expire(self, token, started):
        if self.active == token and self.latest is not None:
            self.cancel_expiry()
            live = getattr(self, "async_vision", False) or getattr(self, "capture_last_ns", None) == started
            lifetime = LIVE_FRAME_NS if live else FRESH_NS
            remaining = lifetime-(perf_counter_ns()-started)
            if remaining <= 0:
                payload = self.latest
                self.review_input = self.g54_input = None
                if self.desktop:
                    self.clear_training("expired")
                self.latest = {**payload, "status": {**payload["status"], "reason": "expired_or_stale_frame",
                                                      "call_cost": None, "pot":None, "wagers":{},
                                                      "hero_to_act":None, "seat_names":()},
                               "table_readings": {**payload["table_readings"],
                                                  "seats": [{**row, "reference": None}
                                                            for row in payload["table_readings"]["seats"]]},
                               "analysis": {"candidate_order": (), "ranking_visible": False,
                                            "scenario_values": (), "history_references": ()}}
                self.write(self.latest)
                self.footer.configure(text="expired_or_stale_frame")
            else:
                self.expiry_timer = self.root.after(
                    math.ceil(remaining / 1_000_000), self.expire, token, started)

    def evaluate(self, observation, state, index, started):
        scenario = scenario_at(self.scenario, index, self.args.demo)
        inputs = select_inputs(observation, state, self.identities.rows())
        # Only model an explicitly bound frame with a verified occupant.
        priors = {}
        if (scenario and scenario["frame"] == index and scenario["source_sha256"] == self.source_hash
                and scenario.get("range_model", True)):
            group = scenario.get("range_history")
            if group and (group["sb"], group["bb"]) != (3, 6):
                group = None
            for seat, identity in enumerate(inputs.identities, 1):
                if group and identity.player is not None and seat != scenario["hero_seat"]:
                    key = identity.player, tuple(sorted(group.items())), self.source_hash
                    if key not in self.history_cache:
                        self.history_cache[key] = self.identities.directory.prior_at(identity.player, group, self.source_hash)
                    priors[seat] = self.history_cache[key]
            references = ()
        elif self.args.demo and scenario and scenario["frame"] == index and scenario["source_sha256"] == self.source_hash:
            scenario, references = with_history(scenario, inputs.identities, self.identities.directory)
        else:
            references = ()
        result = review_frame(observation, state, scenario, source_hash=self.source_hash,
                              index=index, received_ns=started, now_ns=perf_counter_ns(), inputs=inputs, priors=priors)
        if not result.route and state.hand_id and state.hand_id == self.observed_route.hand:
            route = tuple(self.observed_route.actions)
            reports = ()
            if inputs.value("hero.to_act") is True and state.visible_cards is not None:
                hero = scenario["hero_seat"] if scenario else 1
                selected = tuple(seat for seat, occupied in enumerate(state.seats or (), 1)
                                 if occupied and seat != hero)
                key = state.hand_id, state.visible_cards, state.hero_cards, selected, route
                if self.range_cache[0] != key:
                    _, reports = estimate_ranges(state.hero_cards, state.visible_cards, selected, route)
                    self.range_cache = key, reports
                else:
                    reports = self.range_cache[1]
            result = replace(result, route=route, ranges=reports)
        if result.ranges:
            named = tuple({**report, "player": inputs.identities[report["seat"]-1].name}
                          for report in result.ranges)
            references = tuple({"seat": report["seat"], "player": report["player"], "metric": metric.upper(),
                                "samples": values[1]} for report in named for metric, values in report["history"].items())
            result = replace(result, ranges=named)
        return replace(result, references=(*result.references, *references) if result.scenarios else ()), inputs.identities

    def can_correct198(self, seat):
        return (self.desktop and self.playing and not getattr(self, "closing", False)
                and not getattr(self, "failed", False) and self.identities.can_correct198(seat))

    def correct_player(self, seat):
        if self.desktop and getattr(self.readouts, "editor198", None):
            token = self.identities.edit_token198(seat, self.can_correct198)
            if token is not None:
                # Keep capturing while the dialog is open. A new occupant or
                # table invalidates the callback even when the seat looks alike.
                edit_player(self.root, self.identities, seat, self.refresh_identity,
                            display_seat=self.readouts.seat_order.index(seat)+1, token198=token)
            return
        if self.review_input and self.identities.can_edit(seat):
            if self.play_callback is not None:
                self.root.after_cancel(self.play_callback)
                self.play_callback = None
            dialog = edit_player(self.root, self.identities, seat, self.refresh_identity,
                                 display_seat=self.readouts.seat_order.index(seat)+1)

            def resume(event):
                if event.widget is dialog and self.playing and self.play_callback is None:
                    self.play_callback = self.root.after_idle(self.play_next)

            dialog.bind("<Destroy>", resume, add="+")

    def _refresh_names216(self):
        """A caption edit is not a capture. Keep the original frame and deadline."""
        self.readouts.refresh_edit198(self.identities.display_labels(), self.can_correct198)
        if not self.review_input or not self.training_frame or not self.g54_input:
            return
        observation, state, index, _ = self.review_input
        original = self.training_frame
        if (original[0] != index or self.g54_input[0] != observation.frame_id
                or perf_counter_ns() >= original[2] or not self.training_fresh90()):
            self.clear_training()
            return
        prior = getattr(self, "_used_names216", None)
        if prior is None or prior[0] != observation.frame_id:
            self.clear_training()
            return
        rows = self.identities.panel_rows216()
        if not any(rows[s-1].player != player for s, player in prior[1].items()):
            return
        # No new action, money or fish evidence. Let TrainingAdvice compare
        # effective model inputs, also when both IDs have no usable history.
        self.g54.reset_profiles()
        try:
            _, evidence = self.g54_recommendation(observation, state, *self.g54_input[1:])
            self.show_training_frame(*original)
            if self.training_frame:
                self.footer.configure(text=evidence)
        except Exception:
            self.clear_training()
            raise

    def refresh_identity(self):
        try:
            self.check_fast90()
        except CaptureError:
            self.clear("采集中断，等待重启", preview=True)
            return
        if self.desktop and getattr(self.identities, "panel_names", False) is True and self.training_advice:
            self._refresh_names216()
            return
        if not self.review_input:
            # The evidence can expire while the user edits a seat. Reflect
            # their correction immediately without reviving any stale values.
            if self.desktop and self.playing:
                if getattr(self.readouts, "editor198", None):
                    self.readouts.refresh_edit198(self.identities.display_labels(), self.can_correct198)
                    if getattr(self, "g54", None):
                        self.g54.reset_profiles()
                    elif getattr(self, "desktop_decision", None):
                        self.desktop_decision.reader.set_lineup({})
                else:
                    self.readouts.update({}, lambda _: False, continuous=True,
                                         identity_labels=self.identities.display_labels())
            return
        original_frame = self.training_frame
        if self.training_advice:
            self.clear_training()
        observation, state, index, size = self.review_input
        if self.desktop and getattr(getattr(self, "tracker", None), "dynamic164", None) is not None:
            self.tracker.dynamic164.observe(state, observation, self.identities)
        started = perf_counter_ns()
        self.cancel_expiry()
        self.active += 1
        if self.desktop:
            result, rows = Review("live_capture"), self.identities.rows()
        else:
            result, rows = self.evaluate(observation, state, index, started)
        payload = panel_payload(observation, state, result, rows)
        self._observe_seats215(payload, observation, state)
        payload["status"]["size"] = size
        if self.desktop:
            payload["status"].pop("table", None)
        monitor = getattr(self, "capture_integrity", None)
        if self.desktop and monitor and monitor.last and monitor.last["frame"] == observation.frame_id:
            payload["ledger"]["integrity87"] = monitor.last
        self.latest = payload
        self.write(payload)
        if self.desktop:
            # Manual correction cannot extend the lifetime of a captured frame.
            origin = getattr(self,"readings_started",None)
            self.expire(self.active,origin if origin is not None else started)
            if self.review_input is None:
                return
        if self.archive is not None:
            self.archive.correct_names(index, state.hand_id, rows)
        self.footer.configure(text=f"Frame {index}  |  {result.reason}")
        if self.g54 and self.g54_input and self.g54_input[0] == observation.frame_id:
            self.g54.reset_profiles()
            if self.training_advice:
                if not original_frame or original_frame[0] != index or perf_counter_ns() >= original_frame[2]:
                    return
            else:
                self.header.configure(text="P2-G5.4 | recalculating identity")
            advice, evidence = self.g54_recommendation(observation, state, *self.g54_input[1:])
            if self.training_advice:
                confirmed = ledger_badge(payload, self.training_result)
                if confirmed is not payload and perf_counter_ns() < original_frame[2]:
                    self.latest = confirmed
                    self.write(confirmed)
                self.show_training_frame(*original_frame)
            else:
                self.header.configure(text=advice)
            self.footer.configure(text=evidence)
            if self.recording:
                self.recording.record_decision(self.recording.count-1, state.hand_id, state.street, (advice, evidence))
        if not self.desktop:
            self.expire(self.active, started)

    def g54_recommendation(self, observation, state, source, frame, log_path, scope):
        self.expire_formal()
        ledger_started = perf_counter_ns()
        tracker = self.readouts.hand_positions
        positions = tracker.update(table_readings(observation, state)) if tracker else {}
        route = self.g54_prefix.actions(state, positions)
        folded_stacks = self.g54_prefix.stack_evidence(state, route, positions)
        if getattr(self.identities, "panel_names", False) is True:
            roster = self.identities.panel_rows216()
            folded = {a.seat for a in route if a.kind == "fold"}
            self._used_names216 = observation.frame_id, {
                s: roster[s-1].player for s in positions if s != 1 and s not in folded}
        else:
            roster = engine_identities(self.identities.rows())
        result = self.g54.evaluate(state, tracker=self.tracker, route=route, folded_stacks=folded_stacks,
                                   positions=positions, identities=roster, source=source,
                                   frame=frame, log_path=log_path, scope=scope, observation=observation)
        if getattr(self.tracker, "panel_folds", False) is True:
            self.tracker.accept_folds217(state, result)
        self.ledger_elapsed = latency80.ms(ledger_started,perf_counter_ns())
        if self.training_advice:
            self.training_result = result
        final = result.get("final_decision") or {}
        status = final.get("decision_status") or result["decision_status"]
        label = f"P2-G5.4 | {status}"
        approved = None if self.training_advice else formal_label(result)
        if approved and self.g54.strategy is not None:
            label = approved
            self.formal_timer = self.root.after(self.live_delay(), self.expire_formal)
        why = result.get("failure_reason") or str(status)
        history = result.get("conditioning") or {}
        if history.get("summary"):
            why += " | " + history["summary"]
        guard = result.get("range_policy_guard")
        if guard and guard["status"] not in {"UNDECIDED", "BASELINE_UNADJUSTED"}:
            why += f' | EV guard {guard["status"]}: {guard["reason"]}'
        replay = (result.get("input_snapshot") or {}).get("replay") or {}
        if replay.get("squid_rules_issue"):
            why += " | " + replay["squid_rules_issue"]
        return label, why

    def live_recommendation(self, frame, observation, state):
        if self.g54:
            self.expire_formal()
            self.g54_input = None
            if not state.hand_id or state.hero_to_act is not True:
                return "P2-G5.4 | Waiting for confirmed hero turn", ""
            from hashlib import sha256

            source = sha256(frame.tobytes()).hexdigest()
            if self.recording:
                log_path = self.recording.video.with_name("p2g54_decisions.jsonl")
                index = self.recording.count-1
                scope = self.recording.video.parent.name
            else:
                log_path = self.args.live_log.with_name(self.args.live_log.stem+".p2g54.jsonl")
                index = int(observation.frame_id.rsplit(":", 1)[-1])
                scope = observation.source_id
            self.g54_input = (observation.frame_id, source, index, log_path, scope)
            return self.g54_recommendation(observation, state, *self.g54_input[1:])

        from cv2 import COLOR_RGB2BGR, cvtColor
        from numpy import asarray
        from replay_turn_probe import read_buttons

        if getattr(self, "decision_hand", None) != state.hand_id:
            self.desktop_decision.pressure.clear()
            self.decision_hand = state.hand_id
        if not state.hand_id or state.hero_to_act is not True:
            return "Waiting for confirmed hero turn", ""
        with frame.resize((556, 984), Image.Resampling.BICUBIC) as crop:
            image = cvtColor(asarray(crop), COLOR_RGB2BGR)
        action = read_buttons(image)
        if action is None:
            return "Action buttons unconfirmed", ""
        lineup = {seat: row.name for seat, row in enumerate(engine_identities(self.identities.rows()))
                  if row.player is not None and row.name}
        if lineup != self.desktop_decision.reader.lineup:
            self.desktop_decision.reader.set_lineup(lineup)
        labels = observation.fields.get("hand.action_labels")
        folded = {seat for seat, label in enumerate(labels.value)
                  if label == "fold"} if labels and labels.value and labels.confidence >= .78 else set()
        active_seats = None
        if state.seats:
            possible = {seat for seat, occupied in enumerate(state.seats) if occupied is not False}
            active_seats = possible - folded
        from ..live_equity import observed_ledger

        ledger = observed_ledger(self.tracker, state, active_seats) if active_seats else None
        tracker = self.readouts.hand_positions
        positions = tracker.update(table_readings(observation, state)) if tracker else {}
        return self.desktop_decision.decide(image, action, active_seats=active_seats,
                                            route=self.observed_route.actions, ledger=ledger,
                                            positions=tuple(sorted(positions.items())))

    def update_identities(self, observation):
        """Process room and seat changes before extending the current hand."""
        seats = self.identities
        previous_room = seats.room
        had_snapshot = getattr(seats, "playback_snapshot", False)
        identity_frame = observation
        changed = False
        if self.desktop:
            fields = observation.fields.copy()
            hint = fields.pop("identity.table_id",None)
            boundary = fields.pop("identity.room_change",None)
            changed = bool(boundary and boundary.value is True and boundary.confidence>=.78)
            if getattr(seats,"panel_names",False) is True:
                # A glyph difference alone cannot establish a new table.
                changed = False
            if changed:
                seats.start_playback()
            observation = replace(observation,fields=fields)
            identity_frame = (replace(observation,fields={**fields,"table_id":hint})
                              if hint else observation)
            observation = without_nickname_ink(observation)
        seats.update(identity_frame)
        if not self.desktop:
            if getattr(self.vision,"nickname_ocr",False) and seats.playback:
                if previous_room and seats.room is None:
                    self.vision.nickname_seats.update(range(1,10))
                elif previous_room and seats.room!=previous_room and all(previous_room):
                    self.vision.nickname_seats.update(
                        s for s in range(1,10) if not seats.anchors.get(s,(None,))[0])
                self.vision.nickname_seats.update(seats.rescan_seats)
                seats.rescan_seats.clear()
            return observation

        # Each OCR request lasts one frame. SeatIdentities owns retry timing.
        self.vision.nickname_seats = (seats.rescan_seats.copy() if seats.playback_snapshot
                                      else set(range(1,10)))
        if getattr(seats,"panel_names",False) is True:
            self.vision.nickname_seats.intersection_update(seats.unlocked260())
            if had_snapshot and not seats.playback_snapshot:
                self.clear_training("room_pending")
                self.g54_input = self.review_input = self.latest = None
                if self.g54:
                    self.g54.reset_profiles()
                elif self.desktop_decision:
                    self.desktop_decision.reader.set_lineup({})
        if not (changed or seats.room_changed or seats.changed_seats):
            return observation

        prior = getattr(self, "_used_names216", None)
        if changed or seats.room_changed or not prior or seats.changed_seats.intersection({1, *prior[1]}):
            self.clear_training("room_changed" if changed or seats.room_changed else "occupant_changed")
        self.g54_input = self.review_input = None
        self.latest = None
        if self.g54:
            self.g54.reset_profiles()
        elif self.desktop_decision:
            self.desktop_decision.reader.set_lineup({})
        if changed or seats.room_changed:
            if getattr(self, "_display187", None):
                self._display187.reset()
            self.tracker.invalidate("identity_table_changed")
            self._reset_seats215()
            self.observed_route = ObservedRoute()
            self.readouts.stable.update({})
            if self.readouts.hand_positions is not None:
                self.readouts.hand_positions.update({})
            if self.g54:
                self.g54_prefix.__init__(self.g54.blinds[0])
            self.decision_hand = None
        else:
            # Do not discard the current action route when the only change
            # is identity evidence for one seat.
            for seat in seats.changed_seats:
                for key in ("empty","bet","stack","squid"):
                    self.readouts.stable.accepted.pop((seat,key),None)
                    self.readouts.stable.pending.pop((seat,key),None)
        return observation

    def advance(self):
        if not self.desktop:
            self.clear("loading_local_frame", preview=True, readouts=False)
            self.root.update_idletasks()
        started = perf_counter_ns()
        try:
            capture = observation = None
            if self.desktop and self.playing:
                if getattr(self, "async_vision", False):
                    completed = self.advanced90()
                    if completed is None:
                        return None
                    (index,timestamp,frame,source,_),capture,observation = completed
                else:
                    polled = self.poll_capture()
                    if polled is None:
                        return None
                    (index,timestamp,frame,source,_),capture = polled
                started,decoded = timestamp,capture["ready_ns"]
            else:
                index, timestamp, frame, source, _ = next(self.frames)
                decoded = perf_counter_ns()
            self.active += 1
            deadline = started+(LIVE_FRAME_NS if capture else FRESH_NS)
            with closing(frame):
                if observation is None:
                    observation = (demo.observation(index, timestamp) if self.args.demo else
                                   self.vision.read(frame, f"{source}:{index}",
                                                    "desktop" if self.desktop else str(self.args.path.resolve()), timestamp))
                vision_ready = perf_counter_ns()
                # Keep room identity hints available to badge continuity checks.
                # They remain separate from table_id and from ledger identity.
                original = without_nickname_ink(observation) if self.desktop else observation
                watch = getattr(self, "stop267", None)
                if watch and self.recording is not None:
                    self.stop_reason267 = watch.observe(original, frame, getattr(self, "_canonical197", None))
                    if self.stop_reason267 and not watch.keep_frame:
                        return False
                self.check_fast90()
                isolated = self.freeze_stale92(capture)
                if isolated:
                    # Preserve this recording and its timestamps without treating a
                    # stale image as renewed identity, hand or route evidence.
                    observation = original
                    state = TableState(self.active, "freeze92", observation.frame_id)
                else:
                    observation = self.update_identities(observation)
                    state = self.tracker.apply(original if self.desktop else observation)
                self.before187(observation, state, isolated)
                audit87 = self.capture_integrity.accept(capture, observation, state) if capture else None
                if audit87 and audit87.get("gap_reason") and getattr(self, "_display187", None):
                    self._display187.reset()
                dynamic = getattr(self.tracker, "dynamic164", None)
                if self.desktop and dynamic is not None:
                    dynamic.observe(state, observation, self.identities,
                                    gap=bool(isolated or (audit87 or {}).get("gap_reason")))
                eligibility140 = getattr(self.tracker,"eligibility140",None)
                if audit87 and isinstance(eligibility140,dict):
                    audit87["eligibility140"] = eligibility140
                rules139 = getattr(self.tracker,"rules139",None)
                if audit87 and isinstance(rules139,dict):
                    audit87["rules139"] = rules139
                if audit87 and audit87["gap_reason"]:
                    self.observed_route = ObservedRoute()
                    if self.g54:
                        self.g54_prefix.mark_gap(audit87["gap_reason"])
                        self.clear_training("capture_gap")
                        self.g54_input = self.review_input = None
                previous_action = self.observed_route.actions[-1] if self.observed_route.actions else None
                if not isolated:
                    self.observed_route.update(observation, state)
                if self.g54 and not isolated:
                    generations = getattr(getattr(self,"identities",None),"occupant_generation",None)
                    if isinstance(generations,(tuple,list)) and len(generations)==10:
                        self.g54_prefix.capture(index,observation,state,generations=generations)
                    else:
                        self.g54_prefix.capture(index,observation,state)
                    if audit87:
                        if audit87["pot"]["status"] == "conflict" and state.hand_id is not None:
                            self.g54_prefix.mark_gap("本帧底池与归集额及各席下注不符")
                        audit87["blocked_reason"] = self.g54_prefix.blocked_reason
                action = self.observed_route.actions[-1] if self.observed_route.actions else None
                self.confirmed_readings = (
                    ("pot.total", (action.seat, "bet"), (action.seat, "stack"))
                    if action is not None and action is not previous_action
                    and action.kind in {"bet", "call", "raise"} and action.seat is not None else ()
                )
                state_ready = perf_counter_ns()
                if self.desktop:
                    if not isolated and self.recording is not None and getattr(self,"audit141",None):
                        from .profiles146 import advance
                        advance(self,state)
                    rows = (SeatIdentity(),)*9 if isolated else self.identities.rows()
                    review = Review("live_capture")
                    if self.recording is not None:
                        saved_rows=recording_identities(rows)
                        self.recording.capture(frame, timestamp, saved_rows)
                        if getattr(self,"audit141",None):
                            from .audit141 import interrupted
                            self.audit141.submit(index,frame,original,saved_rows,
                                stamp=timestamp,blocked=interrupted(self,state,audit87,isolated))
                        self.recording_status()
                else:
                    review, rows = self.evaluate(observation, state, index, started)
                analysis_ready = perf_counter_ns()
                if analysis_ready >= deadline:
                    review = Review("expired_or_stale_frame")
                payload = panel_payload(observation, state, review, rows)
                self._observe_seats215(payload, observation, state)
                payload["status"]["size"] = frame.size
                if audit87:
                    payload.setdefault("ledger", {})["integrity87"] = audit87
                if self.desktop:
                    payload["status"].pop("table", None)
                self.review_input = (observation, state, index, frame.size)
                self.training_result = None
                self.ledger_elapsed = None
                ledger_start = perf_counter_ns()
                superseded = self.superseded90(capture)
                pending138 = self.desktop and recover138.pending(self,observation,state,audit87)
                blocked139 = state.status=="table_rules_conflict"
                blocked140 = state.status=="squid_eligibility_conflict"
                if pending138 or blocked139 or blocked140:
                    review = Review("跨手持鱼资格冲突，暂停本手建议" if blocked140 else "桌规冲突，请核对盲注和玩法" if blocked139 else "采集已恢复，等待可验证的翻前开局")
                    self.clear_training("table_conflict" if blocked139 or blocked140 else "recovery")
                    self.g54_input = self.review_input = None
                recommendation = (self.live_recommendation(frame, observation, state)
                                  if self.desktop and not pending138 and not blocked139 and not blocked140 and not superseded and ledger_start < deadline else None)
                if self.desktop and self.training_result:
                    payload = ledger_badge(payload, self.training_result)
                ledger_end = perf_counter_ns()
                if not superseded and ledger_end < deadline:
                    if self.desktop and state.hero_to_act is not True:
                        from .wagers195 import display_wagers
                        view = payload.get("table_readings")
                        from .continuity197 import matching_canvas
                        extra = display_wagers(view, matching_canvas(self, frame, timestamp))
                        if extra is not None:
                            payload = dict(payload, table_readings=dict(view, display195=extra))
                    height=self.stage.winfo_height() if self.desktop else 510
                    frame.thumbnail((260,510 if height<=1 else min(510,height)))
                    self.photo = ImageTk.PhotoImage(frame, master=self.root)
            widgets_start = perf_counter_ns()
            timing = latency80.stages(started,decoded,vision_ready,state_ready,analysis_ready,ledger_start,
                                      ledger_end,widgets_start,"demo" if self.args.demo else
                                      "capture" if self.desktop else "decode",self.ledger_elapsed)
            if capture:
                timing.update(snapshot_ns=capture["snapshot_ns"],
                              capture_ms=latency80.ms(started,capture["snapshot_ns"]),
                              normalize_ms=latency80.ms(capture["snapshot_ns"],capture.get("normalized_ns", decoded)),
                              fast_scan_ms=latency80.ms(capture.get("normalized_ns"), decoded),
                              capture_queue_ms=latency80.ms(decoded,capture["polled_ns"]),
                              vision_ms=latency80.ms(capture["polled_ns"],vision_ready),
                              capture84=dict(capture,stats=self.capture_stats), integrity87=audit87)
                if "reader_done_ns" in capture:
                    timing.update(vision_ms=latency80.ms(capture["reader_start_ns"],capture["reader_done_ns"]),
                                  reader_queue_ms=latency80.ms(capture["polled_ns"],capture["reader_start_ns"]),
                                  reader_poll_ms=latency80.ms(capture["reader_done_ns"],vision_ready))
            superseded = superseded or self.superseded90(capture)
            if widgets_start >= deadline:
                recommendation = self.training_result = self.g54_input = None
                review = Review("expired_or_stale_frame")
                payload = {"status": {"reason": review.reason, "live_advice": False}}
            if superseded:
                # Retain already-recorded evidence and the ordered action history.
                # This observation must never replace the newer visible state.
                self.g54_input = self.review_input = recommendation = self.training_result = None
                review = Review("freeze92" if self.freeze_stale92(capture) else "superseded_by_fast_read")
                payload = None
                self._superseded186(capture)
            else:
                if widgets_start < deadline:
                    self.preview.configure(image=self.photo, text="Synthetic example" if self.args.demo else "",
                                           compound="bottom")
                self.write(payload,capture=capture,deadline=deadline)
                self.footer.configure(text=f"Frame {index}  |  {review.reason}")
                if recommendation:
                    advice, evidence = recommendation
                    if not self.training_advice:
                        self.header.configure(text=advice)
                    self.footer.configure(text=evidence)
                if self.training_advice:
                    surface = observation.fields.get("surface")
                    path = (self.recording.video.with_name("training_advice.jsonl") if self.recording
                            else self.args.live_log.with_name("training_advice.jsonl"))
                    raw_turn = display222.raw_turn(self, observation, state, index, path, timing)
                    if (observation.status!="ok" or state.evidence!=observation.frame_id
                            or state.hero_to_act is not True or not surface or surface.value!="table"):
                        self.clear_training("occluded247" if observation.status=="table_layout_unconfirmed" else
                                            "not_ready" if raw_turn else
                                            "turn_lost" if state.hero_to_act is not True else "invalid_frame")
                    else:
                        if self.training_result is None:
                            display222.begin(self, index, path, timing, state.hand_id, state.street)
                            self.clear_training("expired" if widgets_start>=deadline else "not_ready")
                        else:
                            expires = min(deadline,perf_counter_ns()+LIVE_FRAME_NS)
                            self.show_training_frame(index, path, expires, timing=timing)
                if self.desktop:
                    if state.evidence==observation.frame_id and observation.status=="ok":
                        self.show_opponent(payload)
                    else:
                        self.clear_wager()
            self.root.update_idletasks()
            rendered = perf_counter_ns()
            if not superseded and self.superseded90(capture):
                superseded = True
                self.g54_input = self.review_input = recommendation = self.training_result = None
                review = Review("freeze92" if self.freeze_stale92(capture) else "superseded_by_fast_read")
                payload = None
                self._superseded186(capture)
            if capture and "reader_done_ns" in capture:
                timing.update(superseded90=superseded, last_clear_seq=self.fast_clear_seq)
            if rendered >= deadline:
                recommendation = None
                review = Review("expired_or_stale_frame")
                self.clear(self.pending_reason92() if self.freeze_stale92(capture) else review.reason, preview=True)
                payload = None
                self.root.update_idletasks()
                rendered = perf_counter_ns()
            if payload and recommendation and recommendation[1] and state.hero_to_act is True and self.recording:
                try:
                    self.recording.record_decision(self.recording.count-1, state.hand_id, state.street, recommendation)
                except OSError as exc:
                    self.last_notice=f"决策日志写入失败 · {exc}"
                    self.archive_status.configure(text=self.last_notice)
            observed_status = payload.get("status", {}) if payload else {}
            phases = latency80.completed(timing,rendered)
            health = getattr(self, "recording_health", None)
            if capture and health:
                health.frames.record(phases, timed_out=rendered >= deadline)
            self.latency.append({"index": index,"latency80":phases, "decode_ms": (decoded-started)/1e6,
                                 "vision_state_ms": (state_ready-decoded)/1e6,
                                 "analysis_ms": (analysis_ready-state_ready)/1e6,
                                 "render_ms": (rendered-analysis_ready)/1e6,
                                 "frame_to_display_ms": (rendered-started)/1e6,
                                 "state": state.status, "reason": review.reason,
                                 "street": state.street, "table": state.table_id,
                                 "hero_to_act": state.hero_to_act,
                                 "visual_hero_to_act": observed_status.get("visual_hero_to_act"),
                                 "surface": observed_status.get("surface"),
                                 "ranking_visible": bool(payload and payload.get("analysis", {}).get("candidate_order")),
                                 "call_cost": observed_status.get("call_cost"),
                                 "live_decision": dict(zip(("recommendation", "evidence"), recommendation))
                                     if payload and recommendation and state.hero_to_act is True else None,
                                 "turn_widget": self.tabs["status"].get("1.0", "end-1c").splitlines()[3]
                                     if payload and "frame" in payload.get("status", {}) else None})
            # Only an active recording owns this extra file. Never emit it for
            # demos, directly injected decisions, or offline benchmark output.
            if self.desktop and self.recording is not None and not self.args.demo:
                if self.latency_stream is None:
                    self.latency_stream = latency80.Stream()
                status = self.training_advice.decision["status"] if self.training_advice else None
                from . import errors136
                errors136.collect(self,observation,state,audit87,isolated=isolated,expired=rendered>=deadline)
                self.latency_stream.submit(self.recording.video.with_name("latency80.jsonl"),
                    dict(frame=index,recorded_frame=self.recording.count-1,hand=state.hand_id,street=state.street,
                         status=status,latency80=phases,advice=getattr(self,"last_training_timing",None)))
            if self.archive is not None:
                self.archive.capture(index, observation, state, rows if self.identities.playback else None)
            if recommendation and payload is not None and state.hero_to_act is True:
                advice, evidence = recommendation
                with self.args.live_log.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"capture_ns": timestamp, "frame": index,
                                          "display_ms": (rendered-started)/1e6,
                                          "hand": state.hand_id, "hero_cards": state.hero_cards,
                                          "board": state.visible_cards, "advice": advice,
                                          "evidence": evidence, "integrity87": audit87}, ensure_ascii=False)+"\n")
            self.latest = payload
            self.readings_started = started
            self.expire(self.active, started)
            return True
        except StopIteration:
            self.done = True
            self.tracker.invalidate("end")
            self.clear("end_of_local_media", preview=True)
            if self.archive is not None:
                self.archive.finish(DEFAULT_HISTORY)
        except (CaptureError, OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, sqlite3.Error) as exc:
            watch = getattr(self,"stop267",None)
            if capture is None and not (watch and watch.pending):
                if recover138.retry(self,exc):
                    if watch:
                        watch.cancel()
                    return None
            self.tracker.invalidate("review_failed")
            self.last_notice=f"{type(exc).__name__} · {exc}"
            message="采集失败 · "+desktop82.explain(exc) if self.desktop else f"{type(exc).__name__}: {exc}"
            self.clear(message,preview=True)
            self.failed = True
            if self.desktop:
                self.frames = source_frames(self.args)
        return False

    def close(self):
        if getattr(self,"closing",False):
            return
        self.closing=True
        self.playing=False
        self.stop_capture()
        self.cancel_expiry()
        if getattr(self,"play_callback",None) is not None:
            self.root.after_cancel(self.play_callback)
            self.play_callback=None
        self.clear_wager()
        if self.training_advice:
            self.clear_training()
        if self.recording is not None:
            self.play_button.configure(text="播放")
            self.clear("正在封存本次录像",preview=True)
            self.finish_recording()
            return
        if getattr(self,"recording_job",None) is not None:
            return
        self.destroy_panel()

    def destroy_panel(self):
        if self.training_advice:
            self.training_advice.close()
        self.frames.close()
        if getattr(self,"latency_stream",None) is not None:
            self.latency_stream.close()
        if self.archive is not None:
            self.archive.close()
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--ldplayer", action="store_true")
    parser.add_argument("--capture-backend",choices=("mss","dxcam"),default="mss",
                        help="Background desktop capture backend during playback")
    parser.add_argument("--ldplayer-training", action="store_true", help="Read-only simulation on your own LDPlayer training table")
    parser.add_argument("--desktop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--blinds", choices=("2/4", "3/6"), default="3/6")
    parser.add_argument("--game", choices=("classic-squid", "standard"), default="classic-squid")
    parser.add_argument("--live-engine", choices=("g54", "legacy"), default="g54")
    parser.add_argument("--g54-bundle", type=Path, help="Exact-source verified G5.4 context and solver database")
    parser.add_argument("--live-log", type=Path, default=Path("poker_ai_pro_live.jsonl"))
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--layout", choices=(NATIVE_LAYOUT, *LAYOUTS), default=NATIVE_LAYOUT)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--content-rect", type=int, nargs=4)
    parser.add_argument("--replay-cues", action="store_true", help="Use limited offline replay anchors")
    parser.add_argument("--archive-db", type=Path, help="Use a separate persistent replay history")
    parser.add_argument("--no-archive", action="store_true", help="Play without saving hands")
    parser.add_argument("--paused", action="store_true", help="Start with one frame and wait")
    parser.add_argument("--review-manifest", type=Path)
    parser.add_argument("--review-sha256")
    parser.add_argument("--identity-db", type=Path, help="History for identities and counts (defaults to project database)")
    parser.add_argument("--tesseract")
    parser.add_argument("--scenario", type=Path, help="Explicit, source-bound offline hypothesis JSON")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--benchmark", type=int, help="Render up to N frames, then print measured timings")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.ldplayer_training and (not args.ldplayer or args.live_engine!="g54"):
        parser.error("--ldplayer-training requires --ldplayer and the default G5.4 engine.")
    if sum((bool(args.demo), args.path is not None, args.desktop is not None, args.ldplayer)) != 1:
        parser.error("Choose --demo, --ldplayer, --desktop or a local media path.")
    if args.desktop:
        _, _, width, height = args.desktop
        if width < 540 or height < 960 or abs(width / height - 556 / 984) > .01:
            parser.error("Desktop capture requires a calibrated portrait region of at least 540 by 960.")
    if args.desktop or args.ldplayer:
        if any((args.scenario, args.archive_db, args.replay_cues, args.content_rect, args.identity_db)):
            parser.error("Desktop mode uses its own capture settings and the official history database.")
        args.layout = H5_831
        args.replay_cues = True
        args.content_rect = (0, 0, *H5_ENCODED_SIZE)
        args.paused = True
    if args.start < 0 or args.step < 1 or (args.benchmark is not None and args.benchmark < 1):
        parser.error("Require start >= 0, step >= 1 and benchmark >= 1.")
    if args.report and not args.benchmark:
        parser.error("--report requires --benchmark.")
    if args.scenario and (args.demo or not args.path.is_file()):
        parser.error("Bind a scenario to a single local video or PNG, or use --demo.")
    try:
        digest, scenario, archive = None, None, None
        h5_video = (args.layout == H5_831 and args.path is not None
                    and args.path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})
        if h5_video:
            args.replay_cues = True
        if args.identity_db is None and DEFAULT_HISTORY.is_file():
            args.identity_db = DEFAULT_HISTORY
        if args.replay_cues and (args.demo or args.layout != H5_831):
            parser.error("Replay cues require a local video with --layout h5-831.")
        if args.no_archive and args.archive_db:
            parser.error("Choose --archive-db or --no-archive.")
        if h5_video and not args.no_archive and not args.benchmark and args.archive_db is None:
            args.archive_db = DEFAULT_REPLAY_DB
        if args.archive_db:
            if not args.replay_cues or not args.path.is_file():
                parser.error("Replay archives require a local video and --replay-cues.")
            if bool(args.review_manifest) != bool(args.review_sha256):
                parser.error("Provide both the review manifest and its source video SHA-256.")
            if args.identity_db and args.archive_db.resolve() == args.identity_db.resolve():
                parser.error("Use a scratch archive separate from the identity database.")
            from ..replay_archive import ReplayArchive
            archive = ReplayArchive(args.archive_db, args.path, args.review_manifest, args.review_sha256,
                                    args.identity_db)
        elif args.review_manifest or args.review_sha256:
            parser.error("Review binding requires an isolated replay archive.")
        if args.demo:
            digest, scenario = "synthetic", demo.scenario()
        elif args.scenario:
            scenario = json.loads(args.scenario.read_text(encoding="utf-8-sig"))
            with args.path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != scenario["source_sha256"]:
                raise ValueError("Scenario source hash does not match the media.")
        if args.ldplayer:
            from ctypes import windll
            windll.user32.SetProcessDPIAware()
        root = tk.Tk()
        try:
            panel = Panel(root, args, scenario, digest, archive)
        except Exception:
            root.destroy()
            raise
    except (ImportError, tk.TclError, OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        if not args.benchmark:
            if not panel.desktop:
                root.after_idle(panel.advance if args.paused or args.demo else panel.toggle_play)
            root.mainloop()
            return 0
        root.wait_visibility()
        last = None
        for _ in range(args.benchmark):
            if not panel.advance():
                break
            last = panel.latest
            root.update()
        if panel.archive:
            # Benchmarks stop at their specified window. Only a decoded end of media closes a partial hand.
            panel.archive.close(finish=panel.done)
        timings = sorted(row["frame_to_display_ms"] for row in panel.latency)
        result = {"source": str(args.path.resolve()) if args.path else "synthetic",
                  "layout": "synthetic" if args.demo else args.layout,
                  "timer": "before decode to Tk widget idle processing, excluding physical redraw",
                  "frames": panel.latency, "archive_events": archive.events if archive else [],
                  "archive_errors": panel.archive.errors if panel.archive else [],
                  "p50_ms": median(timings) if timings else None,
                  "p95_ms": timings[math.ceil(.95*len(timings))-1] if timings else None,
                  "final_frame": last, "terminal_reason": panel.footer.cget("text"),
                  "terminal_analysis_text": panel.tabs["analysis"].get("1.0", "end-1c")}
        output = json_text(result)
        if args.report:
            args.report.write_text(output+"\n", encoding="utf-8")
        else:
            print(output)
        return 0 if timings and not getattr(panel, "failed", False) and (
            panel.archive is None or not panel.archive.errors) else 2
    finally:
        if args.benchmark:
            panel.close()

