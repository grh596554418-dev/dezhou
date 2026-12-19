"""Import verified, settled hands after the capture process has stopped."""

import argparse
from collections import defaultdict
from contextlib import closing
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import unicodedata

from filter_complete import check


ROOT = Path(__file__).resolve().parent
VERBS = {"blind", "call", "raise", "check", "fold", "bet", "allin"}


class NicknameReview(ValueError):
    def __init__(self, observed, candidates):
        self.observed = observed
        self.candidates = candidates
        super().__init__(f"「{observed}」和 {'、'.join(f'「{name}」' for name in candidates)} 是同一个人吗？")


def similar_names(db, name):
    def normalize(value):
        return "".join(unicodedata.normalize("NFKC", value).casefold().split())

    observed = normalize(name)
    candidates = {}
    for alternate, canonical in db.execute(
        """SELECT display_name, display_name FROM players
           UNION ALL SELECT alias, display_name FROM player_aliases JOIN players USING(player_id)"""
    ):
        current = normalize(alternate)
        matcher = SequenceMatcher(None, observed, current, autojunk=False)
        common = sum(part.size for part in matcher.get_matching_blocks())
        width = max(len(observed), len(current))
        if observed == current or (width >= 4 and width-common <= 1) or (
            width >= 5 and width-common <= 2 and matcher.find_longest_match().size >= 3
        ):
            candidates[canonical] = max(candidates.get(canonical, 0), matcher.ratio())
    return sorted(candidates, key=lambda candidate: (-candidates[candidate], candidate))[:3]


def contested_pot(actions, ante):
    streets = defaultdict(lambda: defaultdict(int))
    opens = {}
    matched_open = set()
    for action in actions:
        street = action["street"]
        paid = streets[street]
        seat, kind, amount = action["player_id"], action["action"], action["amount"]
        high = max(paid.values(), default=0)
        if kind in ("raise", "allin", "bet") and street not in opens:
            opens[street] = seat, paid[seat]
        elif kind in ("raise", "allin", "call") and street in opens:
            matched_open.add(street)
        if kind in ("raise", "allin"):
            if amount <= high:
                raise ValueError("加注总额无效")
            paid[seat] = amount
        elif kind in ("blind", "bet", "call"):
            if kind == "call" and paid[seat] + amount != high:
                raise ValueError("跟注金额与待跟金额不符")
            paid[seat] += amount
        elif kind == "check" and paid[seat] != high:
            raise ValueError("仍有金额需要跟注")
    for street, paid in streets.items():
        if street in opens and street not in matched_open:
            seat, before = opens[street]
            paid[seat] = before
            ante += sum(paid.values())
            continue
        amounts = sorted(paid.values(), reverse=True) + [0]
        ante += sum(amounts) - amounts[0] + amounts[1]
    return ante


def import_hand(db, item):
    if item.get("verified_settlement") is not True:
        raise ValueError("缺少核对过的收池证据")
    room, timestamp = (item[key] for key in ("room", "start_time"))
    hero = item.get("hero")
    if hero is None and not item.get("evidence"):
        raise ValueError("旁观录像缺少来源与时间点")
    small, big = item["blinds"]
    if (small, big) not in ((2, 4), (3, 6)) or item["mode"] not in ("classic_squid", "standard"):
        raise ValueError("盲注或玩法无效")
    players = {}
    roster = {}
    for person in item["players"]:
        name = person["name"].strip()
        if not name or name in players:
            raise ValueError("玩家昵称无法唯一确认")
        match = db.execute(
            "SELECT player_id FROM players WHERE display_name=? "
            "UNION SELECT player_id FROM player_aliases WHERE alias=?", (name, name)
        ).fetchall()
        if len(match) > 1:
            raise ValueError("精确昵称与别名指向不同玩家")
        if match:
            player_id = match[0][0]
        else:
            alternatives = similar_names(db, name)
            if alternatives:
                raise NicknameReview(name, alternatives)
            player_id = db.execute("INSERT INTO players(display_name) VALUES(?)", (name,)).lastrowid
        if player_id in roster:
            raise ValueError("多个座位匹配到同一玩家")
        players[name] = player_id
        roster[player_id] = {
            "hole_cards": ",".join(person.get("cards", [])) or None,
            "sample_role": "showdown" if person.get("showdown") else "assistant",
            "position": person.get("position"),
            "net": person.get("net"),
        }
    winners = {players[name] for name in item["winners"]}
    if not winners or (hero is not None and hero not in players) or not room or not timestamp:
        raise ValueError("手牌身份或赢家未确认")
    actions = []
    for event in item["actions"]:
        amount = event.get("amount", 0)
        if type(amount) is not int or amount < 0 or event["action"] not in VERBS:
            raise ValueError("未知行动或金额")
        actions.append(dict(player_id=players[event["player"]], street=event["street"],
                            action=event["action"], amount=amount,
                            is_inferred=int(bool(event.get("unresolved")))))
    blind_actions = [a for a in actions if a["action"] == "blind"]
    if [a["amount"] for a in blind_actions] != [small, big]:
        raise ValueError("大小盲没有完整记录")
    if len({a["player_id"] for a in blind_actions}) != 2:
        raise ValueError("大小盲座位冲突")
    if winners.intersection(a["player_id"] for a in actions if a["action"] == "fold"):
        raise ValueError("弃牌者标为赢家")
    if contested_pot(actions, len(players) * (big // 2)) != item["pot"]:
        raise ValueError("逐街投入与结算底池不一致")
    hero_id = players.get(hero)
    identity = json.dumps([room, timestamp, hero_id], ensure_ascii=False)
    hand_id = "assistant_" + sha256(identity.encode()).hexdigest()[:24]
    board = ",".join(item["board"]) or None
    cards = item["board"] + [card for p in item["players"] for card in p.get("cards", [])]
    if any(not re.fullmatch(r"[2-9TJQKA][cdhs]", card) for card in cards):
        raise ValueError("牌面格式无效")
    if len(cards) != len(set(cards)):
        raise ValueError("牌面有重复牌")
    notes = "收池已核对，" + "、".join(item["winners"]) + "胜。"
    if item.get("mucked"):
        mucked = {players[name] for name in item["mucked"]}
        folded = {event["player_id"] for event in actions if event["action"] == "fold"}
        if (len(winners) != 1 or len(mucked) != 1 or winners & mucked
                or roster.keys() - folded != winners | mucked
                or not all(roster[player]["hole_cards"] for player in winners)
                or any(roster[player]["hole_cards"] for player in mucked)):
            raise ValueError("亮牌、盖牌与收池结果不一致")
        notes += " 赢家亮牌，另一名存活玩家盖牌。"
    if item.get("evidence"):
        notes += " " + item["evidence"]
    hand = dict(hand_id=hand_id, source="assistant_session", pot=item["pot"], board=board, notes=notes)
    reason = check(hand, roster, actions)
    if reason:
        raise ValueError(reason)
    result = db.execute(
        "INSERT INTO hands VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
        (hand_id, hand["source"], f"{small}/{big}", small, big, room, timestamp, board,
         "verified", roster[hero_id]["hole_cards"] if hero_id is not None else None, hero, item["pot"],
         int(item["mode"] == "classic_squid"), notes),
    )
    if result.rowcount == 0:
        return "重复"
    db.executemany("INSERT INTO hand_players VALUES(?,?,?,?,?,?)", [
        (hand_id, player_id, person["hole_cards"], person["position"], person["net"], person["sample_role"])
        for player_id, person in roster.items()
    ])
    db.executemany("INSERT INTO actions VALUES(?,?,?,?,?,?,?,?,?,?)", [
        (hand_id, i, a["player_id"], a["street"], a["action"], a["amount"], a["is_inferred"],
         event["player"], event["action"], None)
        for i, (a, event) in enumerate(zip(actions, item["actions"]), 1)
    ])
    return "入库"


def archive(path, database, nickname_questions=None):
    results = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            db.execute("SAVEPOINT candidate")
            try:
                result = import_hand(db, json.loads(line))
                if result == "重复":
                    db.execute("ROLLBACK TO candidate")
            except NicknameReview as exc:
                db.execute("ROLLBACK TO candidate")
                result = f"待确认昵称：{exc}"
                if nickname_questions is not None:
                    nickname_questions[exc.observed] = str(exc)
            except (KeyError, ValueError, TypeError, AttributeError, sqlite3.IntegrityError) as exc:
                db.execute("ROLLBACK TO candidate")
                result = f"待核对：{exc}"
            finally:
                db.execute("RELEASE candidate")
            results.append((number, result))
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise RuntimeError("导入后发现外键错误")
    return results


def refresh_database():
    for name in ("filter_complete.py", "rebuild_poker_rules.py"):
        subprocess.run([sys.executable, str(ROOT / name)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hands", type=Path)
    args = parser.parse_args()
    for number, result in archive(args.hands, ROOT / "poker.sqlite"):
        print(number, result)
    refresh_database()


if __name__ == "__main__":
    main()
