"""Desktop squid overview and an explicit, hand-bound correction dialog."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from weakref import proxy
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk

from ..capture import CaptureError
from ..seat_rules import CLOCKWISE_SEATS


def number(seat):
    return CLOCKWISE_SEATS.index(seat) + 1


def overview(dynamic, fresh, compact=False):
    ledger = dynamic.ledger
    current = ledger.current
    if current is None:
        return "经典鱿鱼  ·  待核实    " + dynamic.latest["detail"]
    valid = fresh and dynamic.latest["status"] == "verified" and ledger.hand_id == dynamic.hand_id
    flag = "已核实" if valid else "上次记录 · 待核"
    if current.blocked:
        flag = "多名无鱼者离座 · 未结算"
    elif current.complete:
        flag = "已结算"
    held = current.holders
    hero = ledger.seats.get(1)
    mine = ("本方有鱼" if hero in held else "本方无鱼") if hero else "本方未参轮"
    if compact:
        return (f"鱿鱼 {ledger.serial}轮 · {flag}  在座/累计 {len(current.seated)}/{len(current.players)}  "
                f"总{current.total} · 持{len(held)} · 余{current.remaining}   赔付 {current.liability_bb} BB  {mine}")
    return (f"鱿鱼 第{ledger.serial}轮  ·  {flag}    参轮在座 {len(current.seated)} / 累计 {len(current.players)}人"
            f"    总 {current.total} · 持 {len(held)} · 余 {current.remaining}    "
            f"离座 有鱼 {len(current.away & held)} / 无鱼 {len(current.away-held)}    "
            f"赔付 {current.liability_bb} BB（{current.liability_bb*current.bb}）    {mine}")


def history(dynamic, directory):
    """Use only exact database identities or last seen seat numbers."""
    ledger = dynamic.ledger
    events = ledger.events
    current = ledger.current
    if not current:
        return "尚未建立本轮账本。"
    known = {"id." + sha256(f"id:{p}".encode()).hexdigest(): name
             for p, (name, _) in directory.players.items()}
    last = {}
    rows = []
    kinds = {"start": "建账", "hand": "换手", "next": "新轮", "correct": "人工核对", "restart": "自动分段"}
    for event in events:
        r = event["state"]
        if event["serial"] == ledger.serial:
            last.update({p: number(s) for s, p in event["seats"].items()})
        held = len(r["holders"])
        total = len(r["players"])-1
        reason = " · " + event["reason"] if event["reason"] else ""
        rows.append(f"第{event['serial']}轮  {event['hand_id']}  {kinds[event['kind']]}  "
                    f"总 {total} · 持 {held} · 余 {total-held} · 离座 {len(r['away'])}{reason}")
    lines = ["本轮离座记录"]
    for p in sorted(current.away):
        where = f"原 {last[p]} 号位" if p in last else "补录离座"
        state = "已持鱼" if p in current.holders else "无鱼，仍有赔付责任"
        lines.append(f"{where}  ·  {known.get(p,'身份未关联')}  ·  {state}")
    if not current.away:
        lines.append("暂无离座记录")
    if current.complete and current.loser in current.away:
        lines.append("末鱼自动判负，离座未持鱼者承担赔付。")
    lines.extend(["", "剩最后一条时，唯一离座的无鱼玩家判负。两名无鱼者离座时本轮不结算。",
                  "跨轮缺少结算画面时不推断旧轮赢家。", "", "本次账本记录（最近在前）", *reversed(rows)])
    return "\n".join(lines)


def review206(dynamic, screen):
    """Explain the current evidence, independently of an open manual draft."""
    if screen is None:
        pending = getattr(dynamic._ids, "transitions", {})
        slots = sorted(number(s) for s in pending if s in CLOCKWISE_SEATS)
        if slots:
            return "换人核对中  " + "、".join(map(str,slots)) + " 号位，等待稳定画面。"
        return "暂无可提交的名单，请等前注、发牌和座位核实。"
    waiting = sorted(map(number,screen["unknown"]))
    flags = ["发牌 %d 人" % len(screen["dealt"]), "直读持鱼 %d 人" % len(screen["holders"])]
    if waiting:
        flags.append("鱼标待核 " + "、".join(map(str,waiting)) + " 号位")
    if type(screen["remaining"]) is int:
        flags.append("屏幕余 %d 条" % screen["remaining"])
    else:
        flags.append("余数待核，暂不能提交")
    if dynamic._gap:
        flags.append("前段断档，请单独核实离座人数")
    return "    ".join(flags)


def estimate206(dealt, held, away, remaining, bb):
    """Arithmetic preview only. It never fills a seat or writes evidence."""
    total = dealt + sum(away) - 1
    owned = held + away[0]
    left = total - owned
    if left == 1 and away[1] == 1:
        return "仅一名未持鱼者离座且剩最后一条，请核实是否已自动结算。"
    note = f"草稿  共 {total} 条，持有 {owned} 条，余 {left} 条。"
    if type(remaining) is not int or remaining != left:
        return note + "与屏幕余数未对齐，请检查座位和离座人数。"
    if away[1] >= 2:
        return note + "多名未持鱼者离座，本轮暂停结算。"
    return note + f"余数一致，仍需核对离座人数。末位赔付 {total*6} BB（{total*6*bb}）。"


class SquidBar:
    def __init__(self, panel, shell):
        # A strong Panel -> SquidBar -> Panel cycle can defer Tk variable
        # destruction to whichever worker happens to run cyclic collection.
        self.panel = proxy(panel)
        self.dynamic = panel.tracker.dynamic164
        self.window = None
        self.form_key = None
        self.bar = ttk.Frame(shell)
        self.bar.pack(fill="x", pady=(0, 2))
        self.button = ttk.Button(self.bar, text="鱿鱼账本", command=self.show)
        self.button.pack(side="right")
        self.label = ttk.Label(self.bar, width=1, anchor="w", foreground="#195D69")
        self.label.pack(side="left", fill="x", expand=True)
        self._font = font.nametofont("TkDefaultFont", root=panel.root)
        self._marker = None
        self._history_key = None
        self.label.bind("<Configure>", self._resize, add="+")
        self.refresh(False)

    def _resize(self, event):
        self._marker = None
        self.refresh(self._fresh())

    def refresh(self, fresh):
        marker = overview(self.dynamic, fresh)
        if marker != self._marker:
            self._marker = marker
            compact = self._font.measure(marker) + 12 > self.label.winfo_width()
            self.label.configure(text=overview(self.dynamic, fresh, compact=True) if compact else marker)
        if self.window is not None and self.window.winfo_exists():
            notice = self.dynamic.latest["detail"] if fresh else "等待新画面，旧记录仅供核对"
            screen = self.dynamic.screen() if fresh else None
            self.summary.configure(text=marker + "\n" + notice + "\n" + review206(self.dynamic, screen))
            if self.form_key and (not screen or self._draft_key(screen) != self.form_key):
                self.form_key = None
                self._preview()
                self.notice.configure(text="当前画面或名单已变化，草稿已失效。请重新读取当前手。")
            ledger = self.dynamic.ledger
            key = ledger, ledger.hand_id, ledger.current
            if key != self._history_key:
                self.history()
                self._history_key = key

    def _dialog_destroyed(self, event):
        if event.widget is not self.window:
            return
        # Release BooleanVar on the owning Tk thread for both user-initiated
        # dialog close and parent shutdown. Do not retain an old hand draft.
        self.window = self.new = self.form_key = self._history_key = None
        self.summary = self.log = self.hand = self.reason = self.notice = None
        self.options = self.away = self.load_button = self.commit_button = None
        self.preview = self.yes206 = self.no206 = None

    def show(self):
        if self.window is not None and self.window.winfo_exists():
            self.window.lift()
            return
        self.window = w = tk.Toplevel(self.panel.root)
        w.title("经典鱿鱼 · 本轮账本")
        w.transient(self.panel.root)
        w.bind("<Destroy>", self._dialog_destroyed, add="+")
        box = ttk.Frame(w, padding=12)
        box.pack(fill="both", expand=True)
        self.summary = ttk.Label(box, foreground="#195D69", anchor="w", wraplength=690, width=88)
        self.summary.pack(fill="x", pady=(0,8))
        tabs = ttk.Notebook(box)
        tabs.pack(fill="both", expand=True)
        entry = ttk.Frame(tabs, padding=10)
        log = ttk.Frame(tabs, padding=10)
        tabs.add(entry, text="本手核对与补录")
        tabs.add(log, text="离座与变化记录")
        self.log = tk.Text(log, wrap="word", width=68, height=17, padx=6, pady=6)
        scroll = ttk.Scrollbar(log, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        tabs.bind("<<NotebookTabChanged>>", lambda e:self.history())
        self.hand = ttk.Label(entry, text="等待读取当前手")
        self.hand.pack(anchor="w")
        grid = ttk.Frame(entry)
        grid.pack(fill="x", pady=8)
        self.options = {}
        for col, seat in enumerate(CLOCKWISE_SEATS):
            ttk.Label(grid, text=f"{col+1} 号").grid(row=0, column=col, padx=3)
            option = ttk.Combobox(grid, values=("待核", "有", "无"), width=5, state="readonly")
            option.grid(row=1, column=col, padx=3)
            self.options[seat] = option
            option.bind("<<ComboboxSelected>>", self._preview)
        quick = ttk.Frame(entry)
        quick.pack(fill="x",pady=3)
        self.yes206 = ttk.Button(quick, text="下一待核位有鱼", command=lambda: self._fill("有"))
        self.no206 = ttk.Button(quick, text="下一待核位无鱼", command=lambda: self._fill("无"))
        self.yes206.pack(side="left")
        self.no206.pack(side="left", padx=6)
        ttk.Label(quick, text="按面板座号逐席填选，确认后才写入账本").pack(side="left")
        row = ttk.Frame(entry)
        row.pack(fill="x", pady=5)
        self.away = []
        for name in ("离座已持鱼人数", "离座未持鱼人数"):
            ttk.Label(row,text=name).pack(side="left")
            value = ttk.Entry(row, width=5)
            value.pack(side="left", padx=(6,18))
            self.away.append(value)
            value.bind("<KeyRelease>", self._preview)
        self.new = tk.BooleanVar(master=w)
        ttk.Checkbutton(row, text="确认另开新轮", variable=self.new).pack(side="left")
        ttk.Label(entry, text="核对原因（必填）").pack(anchor="w",pady=(6,2))
        self.reason = ttk.Combobox(entry, values=("已核对遮挡座位的鱼标", "已核对离座及返回人数",
                                                "已核对本轮完整名单和持鱼状态", "已核对新轮开始"))
        self.preview = ttk.Label(entry, wraplength=640, foreground="#195D69")
        self.reason.pack(fill="x")
        self.preview.pack(fill="x", pady=4)
        ttk.Label(entry, wraplength=650, text=(
            "按面板座号选择持鱼情况。未发牌座位不可选。离座人数包含仍参与本轮结算的玩家。"
            "更正离座人数会将对应组改为匿名补录。仅更新本轮账本，不修改历史库。"
            "剩余数必须和桌面一致，有争议时暂停采用相关建议。")).pack(anchor="w", pady=10)
        buttons = ttk.Frame(entry)
        buttons.pack(fill="x")
        self.load_button = ttk.Button(buttons, text="读取当前手", command=self.load)
        self.load_button.pack(side="left")
        self.commit_button = ttk.Button(buttons, text="确认并复核", command=self.commit)
        self.commit_button.pack(side="right")
        self.notice = ttk.Label(box, wraplength=660, foreground="#924500")
        self.notice.pack(fill="x", pady=7)
        files = ttk.Frame(box)
        files.pack(fill="x")
        ttk.Button(files, text="保存账本", command=self.save).pack(side="left")
        ttk.Button(files, text="恢复同轮账本", command=self.restore).pack(side="left",padx=5)
        ttk.Label(files, text="恢复须重新核实桌号、身份、座位和鱼标").pack(side="left",padx=5)
        ttk.Button(files, text="关闭", command=w.destroy).pack(side="right")
        self.refresh(self._fresh())
        self.load()

    def history(self):
        self.log.configure(state="normal")
        self.log.delete("1.0","end")
        self.log.insert("end",history(self.dynamic, self.panel.identities.directory))
        self.log.configure(state="disabled")

    def _fresh(self):
        p = self.panel
        data = self.dynamic.latest
        return bool(p.playing and p.review_input and p.review_input[0].frame_id == data.get("frame_id")
                    and 0 <= perf_counter_ns()-data["capture_ns"] < 2_000_000_000)

    def _capture(self):
        self.panel.check_fast90()
        d = self.dynamic
        screen = d.screen()
        if not self._fresh() or screen is None:
            raise ValueError("尚无当前有效发牌名单，请在画面稳定时读取当前手。")
        # Keep the draft usable across frame updates, never a lineup/hand change.
        if d._ids.transitions or self.panel.identities.transitions:
            raise ValueError("座位正在变更，等待稳定后重新读取。")
        return screen, self._draft_key(screen)

    def _draft_key(self, screen):
        d = self.dynamic
        return (d.ledger, d.ledger.serial, d.hand_id, d.room, tuple(screen["dealt"]),
                tuple(self.panel.identities.occupant_generation), tuple(d._sample[0].items()),
                tuple(d._corrections.items()), screen["remaining"], d.ledger.current,
                tuple(screen["unknown"]), tuple(screen["holders"]), d.review_epoch206,
                d._frame[0].dealer, d._frame[1].source_id, d._frame[1].calibration_id)

    def _fill(self, value):
        """Fill exactly one unknown. No implicit assignment or submission."""
        try:
            screen, key = self._capture()
            if key != self.form_key:
                raise ValueError("画面证据已变化，请重新读取当前手。")
            for seat in CLOCKWISE_SEATS:
                if seat in screen["unknown"] and self.options[seat].get() == "待核":
                    self.options[seat].set(value)
                    self._preview()
                    self.notice.configure(text=f"草稿中 {number(seat)} 号位已选「{value}」，尚未提交。")
                    return
            self.notice.configure(text="没有待核鱼标。如需更正，请选择对应座位。")
        except (ValueError, CaptureError) as exc:
            self.notice.configure(text=str(exc))

    def _preview(self, event=None):
        if not self.form_key:
            self.preview.configure(text="请先读取当前手。")
            return
        screen = self.dynamic.screen()
        if not screen or self._draft_key(screen) != self.form_key:
            self.preview.configure(text="草稿已过期，请重新读取当前手。")
            return
        dealt = screen["dealt"]
        missing = [s for s in CLOCKWISE_SEATS if s in dealt and self.options[s].get() == "待核"]
        if missing:
            self.preview.configure(text=f"请核对 {number(missing[0])} 号位，还有 {len(missing)} 个鱼标待确认。")
            return
        if any(not x.get().strip().isdecimal() or len(x.get().strip()) > 5 for x in self.away):
            self.preview.configure(text="请填写两项离座人数。")
            return
        away = [int(x.get()) for x in self.away]
        held = sum(self.options[s].get()=="有" for s in dealt)
        self.preview.configure(text=estimate206(len(dealt), held, away, screen["remaining"], self.dynamic.bb))

    def load(self):
        self.form_key = None
        for option in self.options.values():
            option.set("—")
            option.configure(state="disabled")
        try:
            screen, key = self._capture()
        except (ValueError, CaptureError) as exc:
            self.notice.configure(text=str(exc))
            self.hand.configure(text="本手暂不可补录")
            self._preview()
            return
        self.form_key = key
        self.hand.configure(text=f"当前手 {self.dynamic.hand_id}    屏幕剩余 {screen['remaining'] or '待确认'}")
        for seat in screen["dealt"]:
            option = self.options[seat]
            option.configure(state="readonly")
            option.set("待核" if seat in screen["unknown"] else "有" if seat in screen["holders"] else "无")
        current = self.dynamic.ledger.current
        counts = (len(current.away & current.holders), len(current.away-current.holders)) if current else (0,0)
        for entry, n in zip(self.away, counts):
            entry.delete(0,"end")
            entry.insert(0,str(n))
        self.reason.delete(0,"end")
        self.new.set(False)
        self._preview()
        self.notice.configure(text="已载入当前手，确认前请核对离座人数与持鱼状态。")

    def _clear(self, message):
        self.panel.g54_input = None
        self.panel.clear("鱿鱼账本已变更，等待新证据")
        self.form_key = None
        self._preview()
        self.notice.configure(text=message + "，等待下一帧交叉复核。")
        self.history()

    def commit(self):
        try:
            screen, key = self._capture()
            if key != self.form_key:
                raise ValueError("牌局、座位或鱼标已变化，请重新读取当前手。")
            if type(screen["remaining"]) is not int:
                raise ValueError("屏幕剩余数未核实。")
            if any(self.options[s].get() not in ("有","无") for s in screen["dealt"]):
                self._preview()
                raise ValueError(self.preview.cget("text"))
            holders = {s for s in screen["dealt"] if self.options[s].get()=="有"}
            if any(len(x.get().strip()) > 5 or not x.get().strip().isdecimal() for x in self.away):
                raise ValueError("离座人数请填写非负整数。")
            counts = [int(x.get()) for x in self.away]
            if any(n > 10_000 for n in counts):
                raise ValueError("离座人数过大，请核对。")
            if self.new.get() and (holders or any(counts)):
                raise ValueError("新轮须无持鱼者和离座记录。")
            if not self.reason.get().strip():
                raise ValueError("请选择或填写核对原因。")
            self.dynamic.correct(holders, *counts, reason=self.reason.get().strip(), new_round=self.new.get())
            self._clear("已记录人工核对")
        except (ValueError, CaptureError) as exc:
            self.notice.configure(text=str(exc))

    def save(self):
        target = filedialog.asksaveasfilename(parent=self.window, title="保存鱿鱼账本", defaultextension=".json",
                                             filetypes=[("鱿鱼账本","*.json")])
        if not target:
            return
        try:
            if Path(target).suffix.lower() != ".json":
                raise ValueError("请选择 JSON 文件。")
            self.dynamic.save(target)
            self.notice.configure(text="已保存账本。恢复时须手动确认同一轮，匿名身份请人工补录。")
        except (OSError, ValueError) as exc:
            self.notice.configure(text=str(exc))

    def restore(self):
        try:
            _, key = self._capture()
            path = filedialog.askopenfilename(parent=self.window, title="读取鱿鱼账本",
                                              filetypes=[("鱿鱼账本","*.json")])
            if not path or not messagebox.askyesno("恢复同一轮", "确认存档来自当前牌桌尚未结束的同一轮？"
                    "确认后将替换本次账本，请先保存原账本。", parent=self.window):
                return
            if self._capture()[1] != key:
                raise ValueError("牌局或座位已变化，未恢复。")
            self.dynamic.restore(path)
            self._clear("已恢复同轮账本")
        except (OSError, ValueError, CaptureError, KeyError, TypeError) as exc:
            self.notice.configure(text=str(exc))

