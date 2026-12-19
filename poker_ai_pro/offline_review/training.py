"""Built-in training only. This entry point has no capture or external input."""
import argparse
from fractions import Fraction
from itertools import combinations
import tkinter as tk
from tkinter import ttk

from ..live_panel_version import LIVE_PANEL_VERSION
from ..poker_math.cards import DECK
from ..poker_math.examples import MAIN_FIRST, SYNTHETIC_EXTRAS
from ..poker_math.ledger import Action, build_ledger
from ..poker_math.settlement import settle
from ..poker_math.value import Branch, incremental_ev

HERO = ("8c", "Tc")
BOARDS = (("2c", "7d", "9h", "Js"), ("2c", "7d", "9h", "3s"))
WAIT_MS = 60_000
BUTTONS = dict(fold="弃牌", call="跟注")


def calculate(index):
    board = BOARDS[index]
    stacks = {1: 100, 2: 21}
    prefix = (Action("preflop",1,"wager",3,"incremental"),
              Action("preflop",2,"check"),
              Action("flop",2,"check"), Action("flop",1,"check"),
              Action("turn",2,"wager",12,"incremental"))
    opened = build_ledger(stacks,1,2,prefix)
    results = {}
    for move in BUTTONS:
        action = (Action("turn",1,"wager",12,"incremental") if move=="call"
                  else Action("turn",1,"fold"))
        ledger = build_ledger(stacks,1,2,(*prefix,action),closed=True)
        branches = []
        for opponent in combinations(("Ac","Ad","Ah","As"),2):
            for river in DECK:
                if river in (*board,*HERO,*opponent):
                    continue
                holes = {1:HERO,2:opponent}
                final_board = (*board,river)
                result = settle(ledger,board=final_board,holes=holes,button=1,
                                rules=MAIN_FIRST,extras=SYNTHETIC_EXTRAS)
                branches.append(Branch(river,Fraction(1),ledger,result,len(opened.entries)))
        results[move] = incremental_ev(move,1,branches)
    return board, results


class Training:
    def __init__(self, root):
        self.root = root
        self.index = -1
        self.timer = None
        self.pending = False
        root.title(f"Poker AI Pro | 内置训练桌 | 版本 {LIVE_PANEL_VERSION}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        layout = ttk.Frame(root,padding=20)
        layout.grid(sticky="nsew")
        self.cards = ttk.Label(layout,font=("Segoe UI",14))
        self.cards.grid(sticky="w")
        self.details = ttk.Label(layout,justify="left",wraplength=620)
        self.details.grid(sticky="w",pady=(8,12))
        toolbar = ttk.Frame(layout)
        toolbar.grid(sticky="w")
        self.buttons = {}
        for move, label in BUTTONS.items():
            button = ttk.Button(toolbar,text=label,command=lambda action=move:self.choose(action))
            button.pack(side="left",padx=(0,8))
            self.buttons[move] = button
        ttk.Button(toolbar,text="下一手",command=self.next_hand).pack(side="left")
        self.next_hand()

    def clear(self, message):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.pending = False
        for button in self.buttons.values():
            button.state(["disabled"])
        self.details.configure(text=message)

    def next_hand(self):
        self.clear("")
        self.index = (self.index+1)%len(BOARDS)
        board, values = calculate(self.index)
        self.cards.configure(text=f"转牌 {' '.join(board)}   |   底牌 {' '.join(HERO)}")
        if any(value.net_ev is None or value.unresolved for value in values.values()):
            self.details.configure(text="证据不足，当前未出建议")
            return
        ranked = sorted(values,key=lambda move:values[move].net_ev,reverse=True)
        best = [BUTTONS[move] for move in ranked if values[move].net_ev==values[ranked[0]].net_ev]
        rows = [f"{BUTTONS[move]} {12 if move=='call' else 0}   EV {float(values[move].net_ev):+.2f}"
                for move in ranked]
        self.details.configure(text=(
            "轮到本方 | 底池 30 | 对手转牌全下 12\n"
            "模拟下注建议（条件模拟）  "+ " / ".join(best)+"\n"+
            "\n".join(rows)+
            "\n假设：对手 AA 等权，枚举所有合法河牌。抽水 3%，封顶 18，向下取整。"))
        for button in self.buttons.values():
            button.state(["!disabled"])
        self.pending = True
        self.timer = self.root.after(WAIT_MS, self.expire)

    def expire(self):
        self.timer = None
        self.clear("建议已过期，请点下一手")

    def choose(self, move):
        if self.pending:
            self.clear("已选择 "+BUTTONS[move]+"，本手训练结束")

    def close(self):
        self.clear("")
        self.root.destroy()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = tk.Tk()
    Training(root)
    root.mainloop()


if __name__=="__main__":
    main()
