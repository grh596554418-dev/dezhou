"""Local WePoker H5 capture and replay assistant for the calibrated layout."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, Full, Queue
import re
from threading import Thread
from time import perf_counter
import sys

import cv2
import numpy as np
import pytesseract
import yaml

from replay_turn_probe import DEFAULT_HISTORY, load_opponents, read_buttons
from table_reader import SquidReader, browser_chrome, split_pot_components, table_numbers, table_wagers


ROOT = Path(__file__).resolve().parent
RECORDER = Path.home() / "Desktop/111/poker_recorder"
RANKS = "23456789TJQKA"
RETRYABLE_READS = {
    "牌面未读清", "庄位未读清", "金额识别失败", "金额或底池未核对",
    "待跟金额与桌面投入不符", "有效后手未核对",
}
SEAT_CENTERS = ((278, 689), (447, 554), (447, 397), (447, 243),
                (324, 153), (228, 153), (109, 243), (109, 397), (109, 554))
NAME_CENTERS = ((278, 673), (447, 511), (447, 353), (447, 201),
                (327, 116), (228, 116), (108, 201), (108, 353), (108, 511))
SEAT_LABELS = ("底部座", "右下座", "右侧中座", "右上座", "顶部右座",
               "顶部左座", "左上座", "左侧中座", "左下座")


class Reader:
    def __init__(self, recorder, mode, blinds):
        sys.path.insert(0, str(recorder))
        from recognize import Recognizer, match_card_with_color

        self.config = yaml.safe_load((recorder / "config.yaml").read_text(encoding="utf-8"))
        self.config["templates_dir"] = str(recorder / "templates")
        self.cards = Recognizer(self.config)
        self.match_card = match_card_with_color
        self.full_height_board = {}
        for path in (ROOT / "assistant_board_templates").glob("*.png"):
            data = np.frombuffer(path.read_bytes(), np.uint8)
            self.full_height_board[path.stem] = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        self.dealer_template = self.template("dealer_button")
        self.action_templates = [self.template(f"action_{action}") for action in ("bet", "raise")]
        self.squid_reader = SquidReader()
        self.blinds = blinds
        self.mode = mode
        self.profiles = {}
        self.lineup = {}
        self.recognized_profiles = {}
        self.seat_identities = {}
        self.name_templates = {}
        templates = ROOT / "assistant_name_templates"
        names = json.loads((templates / "names.json").read_text(encoding="utf-8"))
        for filename, name in names.items():
            data = np.frombuffer((templates / filename).read_bytes(), np.uint8)
            template = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            self.name_templates.setdefault(name, []).append(template)
        self.recognized_profiles = load_opponents(
            DEFAULT_HISTORY, self.name_templates, "/".join(map(str, blinds)), mode == "鱿鱼局", live=True
        )

    @staticmethod
    def template(name):
        data = (ROOT / f"{name}_reference.png").read_bytes()
        template = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise ValueError(f"无法加载参考图 {name}")
        return template

    def set_lineup(self, lineup):
        by_name = load_opponents(DEFAULT_HISTORY, lineup.values(),
                                 "/".join(map(str, self.blinds)), self.mode == "鱿鱼局", live=True) if lineup else {}
        self.profiles = {seat: by_name[name] for seat, name in lineup.items()}
        self.lineup = dict(lineup)

    def observe_names(self, frame):
        if not self.name_templates:
            return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for seat, (x, y) in enumerate(NAME_CENTERS):
            area = gray[y-14:y+(42 if seat == 0 else 32), x-58:x+58]
            scores = sorted(
                (max(float(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED).max())
                     for template in templates), name)
                for name, templates in self.name_templates.items()
            )
            first, second = scores[-1], scores[-2] if len(scores) > 1 else (0, "")
            ax, ay = SEAT_CENTERS[seat]
            if seat == 0:
                ay += 54
            # The action countdown covers the center of the avatar.
            badge = np.vstack((gray[ay-19:ay-5, ax-10:ax+17],
                               gray[ay+14:ay+25, ax-10:ax+17]))
            if first[0] >= .87 and first[0] - second[0] >= .08:
                self.seat_identities[seat] = first[1], badge
            elif seat in self.seat_identities:
                _, prior_badge = self.seat_identities[seat]
                same_avatar = cv2.matchTemplate(badge, prior_badge, cv2.TM_CCOEFF_NORMED)[0, 0]
                if same_avatar < .86:
                    self.seat_identities.pop(seat)

    def dealer(self, gray):
        candidates = []
        for seat, (x, y) in enumerate(SEAT_CENTERS):
            # The button is beside a stack, below the avatar. Allow both sides.
            padding = 82 if seat == 0 else 65
            area = gray[y+19:y+102 if seat == 0 else y+86, max(x-padding, 0):x+padding]
            scores = cv2.matchTemplate(area, self.dealer_template, cv2.TM_CCOEFF_NORMED)
            candidates.append((float(scores.max()), seat))
        first, second = sorted(candidates, reverse=True)[:2]
        return first[1] if first[0] >= .83 and first[0] - second[0] >= .035 else None

    def read_cards(self, frame, gray, rects, templates):
        cards = []
        visible = 0
        for rect in rects:
            x, y, w, h = (rect[k] for k in ("x", "y", "w", "h"))
            area = gray[y:y+h, x:x+w]
            if area.mean() < 130:
                continue
            visible += 1
            card, _ = self.match_card(frame[y:y+h, x:x+w], area, templates, self.cards.threshold)
            cards.append(card)
        return cards, visible

    def observe(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hero, _ = self.read_cards(frame, gray, self.cards.hero_cards_rects, self.cards.hero_templates_merged)
        board, visible = self.read_board(frame, gray)
        if len(hero) != 2 or visible not in (0, 3, 4, 5) or not all(hero + board):
            return None
        if len(set(hero + board)) != len(hero + board):
            return None
        return hero, board, self.dealer(gray)

    def read_board(self, frame, gray):
        if browser_chrome(frame):
            return self.read_cards(frame, gray, self.cards.board_rects, self.cards.templates)
        cards = []
        for x in range(158, 355, 49):
            # The upper right corner is blank on both normal and dimmed cards.
            corner = frame[432:439, x+27:x+41]
            if np.median(corner) < 110 or np.median(np.ptp(corner, axis=2)) > 32:
                cards.append((False, None))
                continue
            color = frame[427:495, x:x+46]
            card, _ = self.match_card(color, gray[427:495, x:x+46],
                                      self.full_height_board, self.cards.threshold)
            cards.append((True, card))
        count = max((index for index, (present, _) in enumerate(cards, 1) if present), default=0)
        return [card for _, card in cards[:count]], count

    def aggressor(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        seats = []
        for seat, (x, y) in enumerate(SEAT_CENTERS[1:], 1):
            area = gray[y-56:y-25, x-31:x+31]
            if any(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED).max() >= .83
                   for template in self.action_templates):
                seats.append(seat)
        return seats[0] if len(seats) == 1 else None

    def opponent_wagers(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        labels = {}
        for seat, (x, y) in enumerate(SEAT_CENTERS[1:], 1):
            x0, y0 = x-37, y-62
            area = gray[y0:y-12, x0:x+37]
            matches = [cv2.minMaxLoc(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED))
                       for template in self.action_templates]
            first = max(range(2), key=lambda index: matches[index][1])
            _, score, _, (dx, dy) = matches[first]
            if score < .83 or score - matches[1-first][1] < .05:
                continue
            # Check label color as well as text so a visible call cannot look like a raise.
            height, width = self.action_templates[first].shape
            chip_label = frame[y0+dy:y0+dy+height, x0+dx:x0+dx+width]
            hue, saturation, _ = np.median(cv2.cvtColor(chip_label, cv2.COLOR_BGR2HSV), axis=(0, 1))
            if saturation < 85 or not ((3 <= hue <= 119) if first == 0 else (3 <= hue <= 35)):
                continue
            labels[seat] = ("下注", "加注到")[first]
        amounts = table_wagers(frame) if labels else None
        return {seat: (label, (amounts[seat] or None) if amounts is not None else None)
                for seat, label in labels.items()}

    def decision(self, frame, available, previous_bettors, observed, seat_profiles, *, active_seats=None, route=(), ledger=None, positions=()):
        hero, board, dealer = observed
        if dealer is None:
            return "庄位未读清", ""
        attacker = self.aggressor(frame)
        to_call = 0
        pot = None
        status = []
        capped = False
        excess = 0
        if self.mode == "鱿鱼局":
            remaining, owners = self.squid_reader.read(frame)
            if remaining is not None:
                status.append(f"鱿鱼剩 {remaining} 条")
                if attacker is not None and attacker in owners:
                    status.append("下注者有鱿鱼标记")
        if available == "call available":
            seats = (0, attacker) if attacker is not None else (0,)
            stacks, bets, pot, _, to_call, balanced = table_numbers(
                frame, facing_bet=True, retry=True, stack_seats=seats
            )
            if not balanced or not to_call or not pot or pot <= to_call:
                return "金额或底池未核对", ""
            difference = max(bet or 0 for bet in bets) - (bets[0] or 0)
            if to_call != difference and (stacks[0] is None or to_call != min(stacks[0], difference)):
                return "待跟金额与桌面投入不符", ""
            status.append(f"总池 {pot}")
            capped = to_call < difference
            if ledger is not None and (capped or board):
                if ledger.ante+sum(ledger.wagers) == pot and all(
                        value == (bet or 0) for value, bet in zip(ledger.current, bets)):
                    model = multiway_call(hero, board, ledger, to_call, route, seat_profiles, attacker, positions)
                    if model is not None:
                        suggestion, explanation = model
                        return suggestion, " | ".join((*status, explanation))
            if active_seats is not None and len(active_seats) > 2 and board and not capped:
                return "多人底池待核对", " | ".join(status)
            if capped:
                if (attacker is None or active_seats != {0, attacker}
                        or bets[attacker] != max(bet or 0 for bet in bets)
                        or any(bet for seat, bet in enumerate(bets) if seat not in active_seats)):
                    return "有效底池待核对", "多人或参与资格未核实"
                pot, excess = effective_call_pot(pot, difference, to_call)
                status.append(f"有效底池 {pot}｜对手未匹配 {excess}｜跟注门槛 {to_call/(pot+to_call):.1%}")
            if attacker is not None and stacks[0] is not None and stacks[attacker] is not None:
                status.append(f"双方当前较短后手 {min(stacks[0], stacks[attacker])}")
        profile = seat_profiles.get(attacker, "")
        if profile:
            status.append(str(profile))
        evidence = "｜".join(status)
        if (to_call and len(board) == 5 and attacker is not None and active_seats == {0, attacker}
                and (capped or route)):
            equity, used = river_call_equity(hero, board, attacker+1, route, profile,
                                             to_call, max(0, pot+excess-bets[attacker]), positions,
                                             wager=bets[attacker])
            if used:
                evidence += "\uff5c\u5386\u53f2 " + "\u3001".join(f"{metric.upper()} {hits}/{count}" for metric, hits, count in used)
            evidence += f"\uff5c\u8303\u56f4\u4f30\u7b97\u6743\u76ca {equity:.1%}\uff08\u62bd\u6c34\u524d\uff09"
            advantage = equity*(pot+to_call)-to_call
            if abs(advantage) < 1e-9:
                return "\u8ddf\u6ce8\u4e0e\u5f03\u724c\u4f30\u7b97\u6301\u5e73", evidence
            return (f"\u8ddf {to_call}" if advantage > 0 else "\u5f03\u724c"), evidence
        text = advise(hero, board, to_call, pot, self.blinds[1], profile,
                      previous_bettors.count(attacker) if attacker is not None else 0)
        if text.startswith("跟") and (attacker is None or stacks[0] is None or stacks[attacker] is None):
            return "有效后手未核对", evidence
        return text, evidence


def multiway_call(hero, board, ledger, cost, route, profiles, attacker, positions=()):
    from poker_ai_pro.live_equity import estimate_call

    try:
        results, history = estimate_call(tuple(hero), tuple(board), ledger, cost, tuple(route),
                                         tuple(sorted(profiles.items())), attacker, positions)
    except ValueError:
        return None
    if not results:
        return None
    details = []
    if history:
        details.append("历史样本 " + ", ".join(f"玩家{11-seat} {metric.upper()} {hits}/{samples}"
                                                for seat, metric, hits, samples in history))
    highest = max(ledger.current)
    behind = {seat: min(ledger.stacks[0]-cost,
                        max(0, ledger.stacks[seat-1]-max(0, highest-ledger.current[seat-1])))
              for seat in ledger.active if seat != 1}
    details.append("跟注后有效后手 " + ", ".join(f"玩家{11-seat} {stack}" for seat, stack in behind.items()))
    for all_call, pots, total, expected, _, _, shares in results:
        label = ("其他待行动玩家都跟注" if all_call else "其他待行动玩家都弃牌") if len(results) > 1 else "跟注后"
        layers = " / ".join(f"池{index} {pot.gross}（权益 {shares[index-1]:.1%}）" if shares[index-1] is not None else f"池{index} {pot.gross}（不可争夺）"
                            for index, pot in enumerate(pots, 1))
        details.append(f"{label}：{layers}；可争夺 {total}；综合权益 {expected/total:.1%}；打平门槛 {cost/total:.1%}；抽水前EV {expected-cost:+.1f}")
    proof = " | ".join(details)
    if all(high < cost for _, _, _, _, _, high, _ in results):
        return "弃牌", proof
    if all(low > cost for _, _, _, _, low, _, _ in results):
        if len(board) < 5 and any(behind.values()):
            return "后续还可下注，跟注价值待核对", proof
        return f"跟 {cost}", proof
    return "跟注价值待确认", proof


def effective_call_pot(total, difference, call):
    """Remove the portion of an opponent wager the hero cannot match."""
    excess = difference-call
    assert 0 < call <= difference <= total
    return total-excess, excess


def river_call_equity(hero, board, opponent, route, profile, call, previous_pot, positions=(), *, wager=None):
    from poker_ai_pro.offline_review.ranges import RouteAction
    from poker_ai_pro.live_profiles import estimate_live_ranges
    from poker_ai_pro.poker_math.cards import best_rank

    board = tuple(board)
    hero = tuple(hero)
    route = tuple(route)
    if not any(action.street == "river" and action.seat == opponent and action.kind in {"bet", "raise"}
               for action in route):
        route += (RouteAction("river", opponent, "bet", wager or call, previous_pot),)
    prior = {}
    for metric in ("VPIP", "PFR"):
        match = re.search(rf"{metric} (\d+)/(\d+)", str(profile))
        prior[metric.lower()] = tuple(map(int, match.groups())) if match else (0, 0)
    ranges, used = estimate_live_ranges(hero, board, (opponent,), route, {opponent: prior},
                                       ((opponent, profile),), positions)
    rank = best_rank(board+hero)
    wins = ties = 0.0
    for cards, weight in ranges[opponent].items():
        opponent_rank = best_rank(board+cards)
        if rank > opponent_rank:
            wins += float(weight)
        elif rank == opponent_rank:
            ties += float(weight)
    history = tuple((metric, hits, count) for (_, metric), (hits, count) in used.items())
    return wins + ties/2, history


def advise(hero, board, call, pot, big_blind, profile, prior_pressure):
    a, b = sorted((RANKS.index(card[0]) for card in hero), reverse=True)
    suited = hero[0][1] == hero[1][1]
    if not board:
        if not call:
            return "过牌"
        premium = a == b and a >= 10 or (a == 12 and b >= 10)
        if not premium and call >= 12 * big_blind:
            return "弃牌"
        if a != b and not suited and (a <= 7 or b <= 2 and a <= 10):
            return "弃牌"
        if premium and call <= 4 * big_blind:
            return f"跟 {call}"
        # Sparse sizing evidence cannot justify widening a marginal call.
        aggression = re.search(r"PFR (\d+)/(\d+)", str(profile))
        if aggression:
            raises, samples = map(int, aggression.groups())
            if samples >= 40 and raises / samples < .06 and not premium and call >= 7 * big_blind:
                return "弃牌"
        return "需核对位置、后手和加注路线"
    if not call:
        return "过牌"

    board_ranks = Counter(card[0] for card in board)
    ranks = Counter(card[0] for card in hero + board)
    suits = Counter(card[1] for card in board)
    all_suits = Counter(card[1] for card in hero + board)
    values = {RANKS.index(card[0]) for card in hero + board}
    if 12 in values:
        values.add(-1)
    straight = any(set(range(start, start+5)) <= values for start in range(-1, 9))
    holding_flush = max(all_suits.values()) >= 5 and max(suits.values()) < 5
    matched = [card for card in hero if card[0] in board_ranks]
    set_or_trips = any(ranks[card[0]] >= 3 for card in hero)
    two_pair = len({card[0] for card in matched}) == 2
    if holding_flush or (straight and max(suits.values()) < 3) or set_or_trips and max(suits.values()) < 3:
        return f"跟 {call}"
    if two_pair and max(suits.values()) < 3 and call / (pot + call) <= .23:
        return f"跟 {call}"
    draw = len(board) < 5 and any(
        count == 4 and count > suits[suit] for suit, count in all_suits.items()
    )
    if draw and call / (pot + call) <= (.16 if len(board) == 4 else .23):
        return f"跟 {call}"
    if not matched and a != b and not draw and not straight:
        return "弃牌"
    if (not two_pair and not set_or_trips and not holding_flush and not straight
            and (prior_pressure or max(suits.values()) >= 3) and call / (pot + call) >= .24):
        return "弃牌"
    if profile:
        return "需核对行动路线和对手范围"
    return "需核对行动路线"


class DecisionSession:
    def __init__(self, reader):
        self.reader = reader
        self.hero = None
        self.dealer = None
        self.pressure = {}

    def decide(self, frame, action, *, active_seats=None, route=(), ledger=None, positions=()):
        observation = self.reader.observe(frame)
        if observation is None:
            return "牌面未读清", ""
        hero, board, dealer = observation
        if hero != self.hero or dealer != self.dealer:
            self.pressure.clear()
            self.hero, self.dealer = hero, dealer
        previous = [seat for street, seat in self.pressure.items() if street < len(board)]
        seats = self.reader.profiles.copy()
        auto = self.reader.seat_identities.copy()
        names = Counter(name for name, _ in auto.values())
        for seat, (name, _) in auto.items():
            if seat and names[name] == 1:
                seats[seat] = self.reader.recognized_profiles[name]
        result = self.reader.decision(frame, action, previous, observation, seats,
                                      active_seats=active_seats, route=route, ledger=ledger, positions=positions)
        if action == "call available":
            self.pressure[len(board)] = self.reader.aggressor(frame)
        return result


def replay(path, reader):
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"无法读取录像 {path}")
    last_key = None
    session = DecisionSession(reader)
    index = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if frame.shape[:2] != (984, 556):
            raise ValueError("录像画面需为 556×984 的校准版式")
        started = perf_counter()
        reader.observe_names(frame)
        key = button_key(frame)
        if key is not None and key != last_key:
            text, opponent = session.decide(frame, key[0])
            print(f"{index/fps:5.1f}s | {text} | {(perf_counter()-started)*1000:.0f} ms"
                  f"{' | '+opponent if opponent else ''}", flush=True)
        last_key = key
        index += 1
    video.release()


def audit(path, reader, timestamps):
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"无法读取录像 {path}")
    try:
        for timestamp in sorted(set(timestamps)):
            video.set(cv2.CAP_PROP_POS_FRAMES, round(timestamp*fps))
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"无法读取录像 {timestamp:g} 秒")
            started = perf_counter()
            betting = read_buttons(frame) == "call available"
            stacks, bets, total, base, call, balanced = table_numbers(frame, betting, retry=True)
            split = split_pot_components(frame) if total and base is None and not betting else ()
            if split and sum(split) == total:
                balanced = True
            ante = reader.blinds[1] // 2
            posted = [amount for amount in bets if amount is not None]
            posting_antes = (
                not betting and total is None and base is None and len(posted) >= 2
                and all(amount == ante for amount in posted)
            )
            numeric_status = ("balanced" if balanced else "posting_antes" if posting_antes
                              else "pot_hidden" if total is None and base is None else "unreconciled")
            remaining, owners = reader.squid_reader.read(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dealer = reader.dealer(gray)
            board, visible_board_cards = reader.read_board(frame, gray)
            reader.observe_names(frame)
            names = {seat: name for seat, (name, _) in reader.seat_identities.items()}
            print(json.dumps(dict(seconds=timestamp, ms=round((perf_counter()-started)*1000, 1),
                                  stacks=stacks, bets=bets, pot=total, bank=base, to_call=call,
                                  balanced=balanced, numeric_status=numeric_status,
                                  split_pots=split, remaining=remaining, squid_seats=owners,
                                  dealer=dealer, board=board, visible_board_cards=visible_board_cards,
                                  database_matches=names), ensure_ascii=False), flush=True)
    finally:
        video.release()


def button_key(frame):
    action = read_buttons(frame)
    if action is None:
        return None
    # Ignore the countdown ring; track changing board and the call amount only.
    amount = frame[727:751, 357:400] if action == "call available" else None
    fingerprint = None if amount is None else cv2.inRange(amount, (145,145,145), (255,255,255))
    number = b"" if fingerprint is None else cv2.resize(fingerprint, (18, 8)).tobytes()
    # Separate streets even if the action button and price happen to be identical.
    board = frame[430:460, 164:397]
    bright_cards = tuple(board[:, x:x+28].mean() > 145 for x in (0, 47, 94, 141, 188))
    return action, number, bright_cards


def record_frames(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (556, 984))
    if not writer.isOpened():
        raise OSError("录像文件无法创建")
    try:
        while True:
            frame = frames.get()
            if frame is None:
                break
            writer.write(frame)
    finally:
        writer.release()


class OpponentWagerFeed:
    def __init__(self):
        self.visible = {}
        self.lines = []

    def update(self, wagers, names):
        for seat, (label, amount) in wagers.items():
            previous = self.visible.get(seat)
            if previous and previous[0] == label and previous[1] is not None and amount is None:
                # A chip animation can hide the amount briefly while the label stays visible.
                continue
            suffix = str(amount) if amount is not None else "金额未读清"
            line = f"{names.get(seat, SEAT_LABELS[seat])} {label} {suffix}"
            if previous == (label, amount, line):
                continue
            if (previous and previous[0] == label and previous[1] in (None, amount)
                    and previous[2] in self.lines):
                index = len(self.lines)-1-self.lines[::-1].index(previous[2])
                self.lines[index] = line
            else:
                self.lines.append(line)
            self.visible[seat] = label, amount, line
        self.visible = {seat: item for seat, item in self.visible.items() if seat in wagers}
        self.lines = self.lines[-3:]
        return "\n".join(self.lines)


def live(reader):
    import tkinter as tk
    from tkinter import messagebox
    from mss import mss

    root = tk.Tk()
    root.title("Zoom11 德州助手")
    root.geometry("390x260")
    root.attributes("-topmost", True)
    message = tk.StringVar(value="把窗口放在牌桌外，再开始")
    wagers_text = tk.StringVar(value="")
    tk.Label(root, textvariable=message, font=("Microsoft YaHei UI", 17), wraplength=380).pack(pady=(20, 8))
    tk.Label(root, textvariable=wagers_text, font=("Microsoft YaHei UI", 11),
             justify="left", anchor="nw", height=3, wraplength=365).pack(fill="x", padx=15)
    region = reader.config["capture"]["region"]
    rect = dict(left=region["x"], top=region["y"], width=region["width"], height=region["height"])
    camera = mss()
    executor = ThreadPoolExecutor(1)
    wager_executor = ThreadPoolExecutor(1)
    wager_feed = OpponentWagerFeed()
    session = DecisionSession(reader)
    frames = Queue(maxsize=25)
    recording_errors = Queue(maxsize=1)
    recording_status = tk.StringVar(value="")
    tk.Label(root, textvariable=recording_status, wraplength=365).pack()
    writer = None
    future = None
    wager_future = None
    last_wager_scan = 0
    current = None
    last_frame = 0
    last_names = 0
    stopped = False
    path = None
    observations = []
    generation = 0
    retries_left = 0
    decision_started = None

    def save_video(path):
        try:
            record_frames(path, frames)
        except (OSError, ValueError, cv2.error) as exc:
            recording_errors.put_nowait(str(exc))

    def start():
        nonlocal writer, path
        directory = ROOT / "assistant_sessions"
        directory.mkdir(exist_ok=True)
        path = directory / f"{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
        writer = Thread(target=save_video, args=(path,), daemon=True)
        writer.start()
        start_button.configure(state="disabled")
        message.set("等待轮到你")
        recording_status.set("录像中")
        tick()

    def tick():
        nonlocal future, current, last_frame, last_names, generation
        nonlocal retries_left, decision_started
        nonlocal wager_future, last_wager_scan
        if stopped:
            return
        try:
            raw = np.asarray(camera.grab(rect))
        except Exception as exc:
            message.set(f"抓屏失败：{exc}")
            return
        frame = cv2.resize(raw[:, :, :3], (556, 984))
        try:
            recording_error = recording_errors.get_nowait()
        except Empty:
            pass
        else:
            recording_status.set(f"录像保存失败：{recording_error}")
        if perf_counter() - last_names >= .19:
            reader.observe_names(frame)
            last_names = perf_counter()
        if writer and writer.is_alive() and perf_counter() - last_frame >= .195:
            try:
                frames.put_nowait(frame)
            except Full:
                pass
            last_frame = perf_counter()
        key = button_key(frame)
        if key != current:
            current = key
            generation += 1
            retries_left = 1
            decision_started = perf_counter() if key is not None else None
            message.set("等待轮到你" if key is None else "正在读牌")
        if future and future[0].done():
            task, submitted = future
            future = None
            if submitted == generation:
                try:
                    text, evidence = task.result()
                except (RuntimeError, pytesseract.TesseractError) as exc:
                    text, evidence = "金额识别失败", str(exc)
                if text in RETRYABLE_READS and retries_left:
                    retries_left -= 1
                else:
                    message.set(text)
                    observations.append({"at": datetime.now().isoformat(timespec="milliseconds"),
                                         "decision_ms": round((perf_counter()-decision_started)*1000),
                                         "advice": text, "opponent_evidence": evidence})
        if key is not None and future is None and message.get() == "正在读牌":
            future = executor.submit(session.decide, frame, key[0]), generation
        if wager_future and wager_future[0].done():
            task, names = wager_future
            wager_future = None
            try:
                wagers = task.result()
            except (RuntimeError, pytesseract.TesseractError):
                pass
            else:
                wagers_text.set(wager_feed.update(wagers, names))
        if wager_future is None and future is None and perf_counter()-last_wager_scan >= .20:
            names = {seat: name for seat, (name, _) in reader.seat_identities.items()}
            names.update(reader.lineup)
            wager_future = wager_executor.submit(reader.opponent_wagers, frame), names
            last_wager_scan = perf_counter()
        root.after(65, tick)

    def stop():
        nonlocal stopped
        stopped = True
        if writer:
            while writer.is_alive():
                try:
                    frames.put(None, timeout=.25)
                    break
                except Full:
                    pass
            writer.join()
        executor.shutdown(wait=False, cancel_futures=True)
        wager_executor.shutdown(wait=False, cancel_futures=True)
        camera.close()
        root.destroy()
        if path:
            inventory = {"video": path.name, "blinds": list(reader.blinds), "mode": reader.mode,
                         "hero": "Zoom11", "decision_log": observations}
            path.with_suffix(".json").write_text(
                json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"录像已保存 {path}", flush=True)
            reviewed = path.with_suffix(".verified.jsonl")
            if reviewed.exists():
                from assistant_archive import archive, refresh_database

                questions = {}
                results = archive(reviewed, ROOT / "poker.sqlite", questions)
                refresh_database()
                print(results, flush=True)
                if questions:
                    messagebox.showinfo("待确认的对手昵称", "\n".join(questions.values()))
            else:
                print("本场录像已保存，等待逐手核对收池与完整行动。", flush=True)

    start_button = tk.Button(root, text="开始本场", command=start)
    start_button.pack(pady=8)
    tk.Button(root, text="结束本场", command=stop).pack()
    root.protocol("WM_DELETE_WINDOW", stop)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorder", type=Path, default=RECORDER)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--audit-at", type=float, nargs="+")
    parser.add_argument("--blinds", choices=("2/4", "3/6"), default="3/6")
    parser.add_argument("--mode", choices=("鱿鱼局", "普通局"), default="鱿鱼局")
    parser.add_argument("--seat", action="append", default=[], metavar="座位=已确认昵称")
    args = parser.parse_args()
    reader = Reader(args.recorder, args.mode, tuple(map(int, args.blinds.split("/"))))
    lineup = {}
    for entry in args.seat:
        seat, name = entry.split("=", 1)
        lineup[int(seat)] = name
    reader.set_lineup(lineup)
    if args.audit_at:
        if not args.replay:
            parser.error("--audit-at requires --replay")
        audit(args.replay, reader, args.audit_at)
    elif args.replay:
        replay(args.replay, reader)
    else:
        live(reader)


if __name__ == "__main__":
    main()
