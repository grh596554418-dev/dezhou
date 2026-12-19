"""Bind panel observations to the isolated P2-G5.4 decision boundary."""
from collections import Counter, deque
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path

from .g54.p1_engine import DecisionEngine
from .g54.p1_rules import derive_limits
from .g54.poker_math.squid_round import RULE_ID
from .g54.state import TableState
from .g54.strategy.sqlite_lookup import SQLiteStrategyLookup, digest, encode
from .seat_rules import after, blind_seats
from .live_equity import observed_ledger, STREETS
from .observation import Field
from .continuity207 import Timeline, RECOGNITION
from .reveal208 import unchanged_reveal
from .quarantine209 import MONEY_GAP, consistent, direct_stacks, isolated_error
from .offline_review.ranges import RouteAction
from .replay_actions import observed_route
from .participants215 import snapshot as participants215, decision_snapshot
from .g54_conditioning import HandProfileSnapshot, history_by_id


VERSION = "P2-G5.4"
STATE_FIELDS = {field.name for field in fields(TableState)}


def opening_prefix(row, order, sb, bb, unit=3):
    """Reconstruct a flat preflop prefix from single-frame posts and visible actions."""
    if row is None or row["street"] != "preflop":
        return None
    funded = len(order)*unit
    bets, labels = row["contributions"], row.get("action_labels")
    if (row.get("collected") != funded or row["pot"] != funded+sum(bets)
            or bets[bb-1] != 2*unit or bets[sb-1] not in (unit, 2*unit)
            or any(bets[seat-1] > 2*unit for seat in order)
            or any(amount for seat, amount in enumerate(bets, 1) if seat not in order)):
        return None
    forced = {sb: unit, bb: 2*unit}
    if row["pot"] == funded+3*unit and not any(labels or ()):
        return []
    if labels is None:
        return None
    index = order.index(bb)+1
    pending = order[index:]+order[:index]
    result = []
    running = funded+3*unit
    waiting = False
    for seat in pending:
        label = labels[seat-1]
        amount = bets[seat-1]-forced.get(seat, 0)
        if amount == 0 and label is None:
            waiting = True
            continue
        if waiting or seat == bb:
            return None
        if label == "call" and amount > 0 and bets[seat-1] == 2*unit:
            delta = amount
        elif label == "fold" and amount == 0:
            delta = None
        else:
            return None
        frame = row["frame"]
        result.append(RouteAction("preflop", seat, label, delta, running,
                                  f"{frame}:{frame}:opening_snapshot_blinds_and_antes", len(result)+1))
        running += delta or 0
    return result if running == row["pot"] else None


def opening_raise244(rows, order, sb, bb, unit):
    """Two adjacent captures of exactly one UTG open with both blinds still posted."""
    if len(rows)<2 or len(order)<3:
        return None
    a,b=rows[:2]
    if (a["street"]!="preflop" or a.get("collected")!=len(order)*unit
            or not a.get("contributions") or len(a["contributions"])!=9
            or not a.get("action_labels")
            or b["frame"]!=a["frame"]+1
            or not 0<b.get("capture_ns",0)-a.get("capture_ns",0)<min(
                a.get("ttl_ns",0),b.get("ttl_ns",0))
            or any(row.get("exclude230") or row.get("folded217") or row.get("all_in220")
                   or row.get("board") for row in (a,b))
            or any(a.get(k) is None or a[k]!=b.get(k) for k in
                   ("street","identity230","epochs230","contributions","pot","collected","action_labels"))):
        return None
    opener=after(bb,order)[0]
    bets=a["contributions"]
    amount=bets[opener-1]
    posts={sb:unit,bb:2*unit,opener:amount}
    if (type(amount) is not int or amount<4*unit or a["pot"]!=a["collected"]+3*unit+amount
            or tuple(bets)!=tuple(posts.get(i,0) for i in range(1,10))
            or tuple(a["action_labels"])!=tuple("raise" if i==opener else None for i in range(1,10))):
        return None
    for row in (a,b):
        direct=row.get("direct209")
        if (not direct or type(direct[opener-1]) is not int or direct[opener-1]<=0
                or direct[opener-1]!=a["direct209"][opener-1]
                or not row.get("stack_candidates") or row["stack_candidates"][opener-1]!=direct[opener-1]):
            return None
    return [RouteAction("preflop",opener,"raise",amount,a["pot"]-amount,
                        f'{a["frame"]}:{b["frame"]}:sole_open_raise244',1)]


def _actors220(before, after, active):
    """Exclude only prior proven all-ins, never infer one from a missing stack."""
    locked = set(before.get("all_in220",()))
    if not locked <= set(active):
        return set()
    for row in (before, after):
        if any(not row["stack_candidates"] or row["stack_candidates"][s-1] not in (None,0)
               for s in locked):
            return set()
    return set(active) - locked


def closing_call(before, after, active, committed):
    """Bind one final full call to two stable snapshots on adjacent streets."""
    prior, current = before["street"], after["street"]
    if (STREETS.index(current)!=STREETS.index(prior)+1
            or not 0<after["frame"]-before["frame"]<=8
            or not after["contributions"] or any(after["contributions"])
            or not before["contributions"] or tuple(committed)!=tuple(before["contributions"])
            or after["pot"]!=after["collected"] or before["pot"] is None
            or after["pot"] is None):
        return None
    high = max(committed)
    actors = _actors220(before,after,active)
    pending = [seat for seat in actors if committed[seat-1]<high]
    if len(pending)!=1:
        return None
    seat = pending[0]
    due = high-committed[seat-1]
    old, new = before["stack_candidates"], after["stack_candidates"]
    if (not old or not new or old[seat-1] is None or new[seat-1] is None
            or new[seat-1]<=0 or old[seat-1]-new[seat-1]!=due
            or after["collected"]-before["pot"]!=due):
        return None
    for index,(left,right) in enumerate(zip(old,new),1):
        if index==seat or index not in actors:
            continue
        if type(left) is not int or left<=0 or left!=right:
            return None
    return RouteAction(prior,seat,"call",due,before["pot"],
                       f'{before["frame"]}:{after["frame"]}:closing_call_at_street_change')


def resolve_equal_price_ties(events, tied_frames, dealt, dealer, big_blind):
    """Place same-price actions in physical order; the bound rules recheck the queue."""
    events = list(events)
    unresolved = set(tied_frames)
    for frame in sorted(tied_frames):
        indices = [index for index,e in enumerate(events) if e["frame"]==frame and e["kind"]!="blind"]
        if not indices:
            continue
        group = [events[index] for index in indices]
        street = group[0]["street"]
        seats = {event["seat"] for event in group}
        if (len(seats)!=len(group) or not seats<=set(dealt)
                or any(event["street"]!=street or event["kind"] not in {"fold","check","call"}
                       or event.get("amount") is None for event in group)
                or len({event.get("street_total") for event in group if event["kind"]=="call"})>1
                or (any(event["kind"]=="call" for event in group)
                    and any(event["kind"]=="check" for event in group))):
            continue
        previous = next((event for event in reversed(events[:indices[0]])
                         if event["street"]==street and event["kind"]!="blind"),None)
        anchor = previous["seat"] if previous else big_blind if street=="preflop" else dealer
        order = after(anchor,dealt)
        for index,event in zip(indices,sorted(group,key=lambda event:order.index(event["seat"]))):
            events[index] = {**event,"basis":event["basis"]+"+clockwise_tie_order"}
        unresolved.remove(frame)
    return events,unresolved


def hidden_auto_fold(rows, route, dealt, street, actor, anchor, frame, paid):
    """Recover only a passed funded seat that faced an unmatched wager."""
    same=[action for action in route if action.street==street]
    previous=same[-1] if same else None
    start=int(previous.evidence.split(":")[0]) if previous else -1
    order=after(previous.seat if previous else anchor,dealt)
    folded={action.seat for action in route if action.kind=="fold"}
    high=max(paid)
    candidates=[seat for seat in order[:order.index(actor)]
                if seat not in folded and paid[seat-1]<high]
    if len(candidates)!=1:
        return None
    seat=candidates[0]
    scoped=[row for row in rows if row["street"]==street and start<=row["frame"]<=frame]
    balanced=[row for row in scoped if row["contributions"] is not None
              and row["contributions"][seat-1]==paid[seat-1]
              and max(row["contributions"])>=high and row["stack_candidates"]
              and type(row["stack_candidates"][seat-1]) is int
              and row["stack_candidates"][seat-1]>0]
    if len(balanced)<2:
        return None
    before,after_row=balanced[0],balanced[-1]
    if after_row["frame"]!=frame or before["stack_candidates"][seat-1]!=after_row["stack_candidates"][seat-1]:
        return None
    banners=[row for row in scoped if before["frame"]<=row["frame"]<=frame
             and row.get("auto_play") and row["auto_play"][seat-1]]
    if len(banners)<2 or any(row["contributions"][seat-1]!=paid[seat-1]
                            or row["stack_candidates"][seat-1]!=before["stack_candidates"][seat-1]
                            for row in scoped if row["contributions"] is not None
                            and row["stack_candidates"] and row["stack_candidates"][seat-1] is not None
                            and before["frame"]<=row["frame"]<=frame):
        return None
    banner=banners[0]
    return RouteAction(street,seat,"fold",None,None,
                       f'{before["frame"]}:{frame}:auto_play_fold_banner_{banner["frame"]}')


def insert_street_closer(route, action, positions, dealer, big_blind):
    """A bracketed payment may precede a later visible zero-cost fold."""
    where=next((i for i,a in enumerate(route)
                if STREETS.index(a.street)>STREETS.index(action.street)),len(route))
    if action.kind=="call":
        left,right=(int(x) for x in action.evidence.split(":",2)[:2])
        first=where
        while first>0:
            candidate=route[first-1]
            if candidate.street!=action.street or candidate.kind!="fold":
                break
            frame=int(candidate.evidence.split(":")[0])
            if not left<frame<=right:
                break
            first-=1
        previous=next((event for event in reversed(route[:first]) if event.street==action.street),None)
        anchor=previous.seat if previous else big_blind if action.street=="preflop" else dealer
        order=after(anchor,positions)
        for index in range(first,where):
            if order.index(action.seat)<order.index(route[index].seat):
                where=index
                break
    route.insert(where,action)


def closing_big_blind_check(before, after_row, active, committed, big_blind, route, unit=3):
    """Only the funded big blind option can close this unraised, level prefix."""
    active = _actors220(before,after_row,active)
    if (before["street"]!="preflop" or after_row["street"]!="flop"
            or not 0<after_row["frame"]-before["frame"]<=8
            or any(after_row["contributions"]) or after_row["collected"]!=before["pot"]
            or after_row["pot"]!=before["pot"]
            or tuple(committed)!=tuple(before["contributions"]) or max(committed)!=2*unit
            or len(active)<2 or big_blind not in active or any(committed[s-1]!=2*unit for s in active)):
        return None
    prefix=[a for a in route if a.street=="preflop"]
    if not prefix or any(a.kind not in {"call","fold"} for a in prefix):
        return None
    if {a.seat for a in prefix}!=set(before.get("dealt",()))-{big_blind}:
        return None
    old,new=before["stack_candidates"],after_row["stack_candidates"]
    if not old or not new or any(old[s-1] is None or old[s-1]<=0 or old[s-1]!=new[s-1] for s in active):
        return None
    return RouteAction("preflop",big_blind,"check",None,before["pot"],
                       f'{before["frame"]}:{after_row["frame"]}:last_big_blind_option_at_street_change')


class LivePrefix:
    """Capture action ribbons and movements from the existing panel observations."""
    def __init__(self, unit=3):
        if type(unit) is not int or unit not in (2,3):
            raise ValueError("Expected 2/4 or 3/6")
        self.unit = unit
        self.hand = None
        self.rows = []
        self.timeline207 = Timeline()
        self.blocked_reason = None
        self.samples209 = deque(maxlen=3)
        self.pending209 = False
        self.excluded209 = []
        self.history229 = deque(maxlen=10)

    def mark_gap(self, reason):
        """Prevent reconstruction across a known break in this hand's evidence."""
        if reason != MONEY_GAP:
            self.pending209 = False
        if self.hand and not self.blocked_reason:
            self.pending209 = reason == MONEY_GAP
            self.blocked_reason = str(reason) or "采集时间不连续"

    def capture(self, index, observation, state, *, ttl_ns=2_000_000_000, generations=()):
        surface = observation.fields.get("surface", Field()).value
        if surface == "lobby":
            self.__init__(self.unit)
        if state.hand_id is None or state.street not in STREETS:
            if self.hand is not None:
                self.timeline207.sample(index, observation, state, ttl_ns, bound=False)
            return
        if self.hand != state.hand_id:
            self.hand, self.rows, self.blocked_reason = state.hand_id, [], None
            self.timeline207 = Timeline()
            self.samples209.clear()
            self.excluded209.clear()
            self.history229.clear()
            self.pending209 = False
        self.samples209.append((index, observation, state))
        self.history229.append((index, observation, state))
        resume247 = None
        timeline = self.timeline207
        if (not self.blocked_reason and timeline.anchor and timeline.pending and self.rows
                and timeline.anchor[2].hero_to_act is True and state.hero_to_act is True
                and all(o.status=="table_layout_unconfirmed" for _,o,_ in timeline.pending)):
            from .resume247 import same_action
            resume247 = same_action((timeline.anchor,*timeline.pending,(index,observation,state)),
                                    self.rows[-1].get("epochs230"),generations)
            if not resume247:
                self.mark_gap("遮挡前后行动证据未核实")
        discontinuity = self.timeline207.sample(index, observation, state, ttl_ns, bound=True)
        restored = False
        if (not self.blocked_reason and state.status == "ok" and len(self.history229)>=3
                and self.history229[-2][2].status == "amount_unconfirmed"):
            from .restore229 import restore
            restored = restore(self.history229,self.rows,discontinuity)
        stamp = observation.capture_ns
        if getattr(state, "evidence", None) not in (None, observation.frame_id):
            self.mark_gap("采集画面与行动证据帧不符")
        elif type(stamp) is not int or stamp < 0 or type(ttl_ns) is not int or ttl_ns <= 0:
            self.mark_gap("采集时间无效")
        elif discontinuity:
            event, samples = discontinuity
            if event["kind"] == RECOGNITION:
                from .opening242 import opening_gap242
                from .route242 import flop_boundary
                if resume247 and not self.blocked_reason:
                    event.update(recovered=True,basis="same_pending_action247")
                elif restored:
                    event.update(recovered=True,basis="balanced_collection229")
                elif not self.blocked_reason and opening_gap242(
                        samples,self.unit,self.rows[-1].get("epochs230") if self.rows else (),generations):
                    event.update(recovered=True,basis="verified_opening242")
                elif not self.blocked_reason and unchanged_reveal(samples):
                    event.update(recovered=True, basis="unchanged_stacks_full_collection"
                                 if samples[0][2].pot == samples[-1][2].pot else "closing_call_collection228")
                elif (not self.blocked_reason and self.rows and
                      self.rows[-1].get("epochs230")==tuple(generations or ())
                      and (basis:=flop_boundary(samples))):
                    event.update(recovered=True,basis=basis)
                else:
                    self.mark_gap("采集连续，识别缺口内行动尚未核实")
            else:
                self.mark_gap("采集时间不连续，无法跨缺口还原本手行动")
        if self.pending209:
            self.pending209 = False
            if (not discontinuity and self.blocked_reason == MONEY_GAP
                    and isolated_error(self.samples209)):
                # The bad row remains in the original recording and the audit
                # trail. It cannot supply a stack, action, or imputed amount.
                self.excluded209.append(self.rows.pop()["frame"])
                self.blocked_reason = None
        labels = observation.fields.get("hand.action_labels", Field())
        auto = observation.fields.get("hand.auto_play", Field())
        base = observation.fields.get("pot.collected", Field())
        collected = base.value if .78 <= base.confidence <= 1 else None
        proof = getattr(state,"collected237",())
        if (proof and state.evidence==observation.frame_id and state.status=="ok"
                and proof[2]==collected and state.pot==observation.fields.get("pot.total",Field()).value):
            collected = proof[1]
        bets = state.contributions
        if (type(state.pot) is not int or type(collected) is not int or not bets or len(bets)!=9
                or any(type(x) is not int or x<0 for x in bets)):
            bets = None
        elif state.pot != collected+sum(bets):
            self.mark_gap("本帧底池与归集额及各席下注不符")
            bets = None
        proof246 = observation.fields.get("board.verified246",Field())
        self.rows.append(dict(frame=index, capture_ns=stamp, ttl_ns=ttl_ns, street=state.street,
                              resume247=resume247,
                              hero246=getattr(state,"hero_to_act",None),
                              verified246=(proof246.reason=="independent_rank_suit246" and .9<=proof246.confidence<=1
                                           and proof246.value==state.visible_cards),
                              epochs230=tuple(generations or ()), seats230=getattr(state,"seats",None),
                              identity230=(observation.source_id,observation.calibration_id,
                                           getattr(state,"table_id",None),getattr(state,"dealer",None)),
                              exclude230=any(observation.fields.get(k,Field()).value for k in
                                  ("hand.side_pot","hand.external_transfers","identity.room_change",
                                   "hand.squid_settlement_animation","hand.settlement_banner")),
                              all_in220=getattr(state,"all_in220",()),
                              folded217=getattr(state,"folded217",()),
                              board=state.visible_cards, collected=collected,
                              action_labels=labels.value if labels.confidence >= .78 else None,
                              auto_play=auto.value if auto.confidence>=.78 else None,
                              contributions=bets, pot=state.pot,
                              stack_candidates=state.stacks, direct209=direct_stacks(observation,state),
                              stack_supplement=tuple(
                                  clue.value if clue.confidence>=.78 else None
                                  for seat in range(1,10)
                                  for clue in (observation.fields.get(f"seat.{seat}.stack_supplement")
                                               or observation.fields.get(f"seat.{seat}.stack_candidate",Field()),))))

    def actions(self, state, positions):
        def gap(reason):
            return (RouteAction(state.street, None, "unknown", evidence=reason),)

        if self.hand != state.hand_id or not self.rows or state.dealer not in positions or len(positions) < 2:
            return gap("Missing confirmed opening positions")
        if self.blocked_reason:
            return gap(self.blocked_reason)
        order = after(state.dealer, positions)
        sb, bb = blind_seats(state.dealer,positions)
        opening = [0]*9
        opening[sb-1], opening[bb-1] = self.unit, 2*self.unit
        first_money = next((row for row in self.rows if row["contributions"] is not None), None)
        reconstructed = opening_prefix(first_money, order, sb, bb, self.unit)
        if reconstructed is None:
            reconstructed = opening_raise244(self.rows, order, sb, bb, self.unit)
        result = observed_route(self.rows, state.dealer, recover_unlabeled=reconstructed is not None,
                                dealt=positions)
        issues = []
        if reconstructed is None:
            issues.extend(gap("Opening posts and first voluntary actions are not uniquely reconciled"))
        if state.contributions is None or self.rows[-1]["contributions"] != state.contributions:
            issues.extend(gap("Collected pot and seat wagers did not reconcile in the decision frame"))
        events, unordered = resolve_equal_price_ties(
            result["actions"],result["unordered_frames"],positions,state.dealer,bb)
        if unordered and reconstructed is not None:
            from .rapid_actions87 import resolve_rapid_actions
            events, unordered = resolve_rapid_actions(self.rows, events, unordered, positions, state.dealer,
                                                       self.unit, first_money, reconstructed)
            if unordered:
                from .route242 import final_raise_fold
                events, unordered = final_raise_fold(self.rows,events,unordered,state,positions)
        if any(reconstructed is None or frame>first_money["frame"] for frame in unordered):
            issues.extend(gap("Several actions first appeared in the same frame"))
        paid = {street: [0]*9 for street in STREETS}
        paid["preflop"] = opening
        route = list(reconstructed or ())
        pending_calls = []
        for action in route:
            paid["preflop"][action.seat-1] += action.amount or 0
        for item in events:
            if reconstructed is not None and item["frame"] <= first_money["frame"]:
                continue
            street, kind, seat = item["street"], item["kind"], item["seat"]
            if kind == "blind":
                continue
            if reconstructed is not None and seat in positions:
                inferred=hidden_auto_fold(self.rows,route,positions,street,seat,
                    bb if street=="preflop" else state.dealer,item["frame"],paid[street])
                if inferred is not None:
                    route.append(inferred)
            if kind in {"call", "raise", "bet"}:
                if type(item["amount"]) is not int:
                    reason = f'Unconfirmed amount at frame {item["frame"]}'
                    unresolved = RouteAction(street, seat, kind, evidence=f'{item["frame"]}:{item["frame"]}:{reason}')
                    if kind=="call":
                        pending_calls.append(unresolved)
                    else:
                        issues.extend(gap(reason))
                    route.append(unresolved)
                    continue
                amount = item["amount"] - paid[street][seat-1] if kind == "raise" else item["amount"]
                if amount <= 0:
                    return gap(f'Unconfirmed wager semantics at frame {item["frame"]}')
                paid[street][seat-1] += amount
            elif kind in {"check", "fold"}:
                amount = None
            else:
                return gap(f'Unsupported action at frame {item["frame"]}')
            evidence = f'{item["frame"]}:{item.get("money_frame", item["frame"])}:{item["basis"]}'
            pot_before = item.get("pot_before")
            if pot_before is None and item.get("prior_money_frame") is not None:
                pot_before = next((row["pot"] for row in self.rows if row["frame"] == item["prior_money_frame"]), None)
            route.append(RouteAction(street, seat, kind, amount, pot_before, evidence, len(route)+1))
        if not issues and getattr(state,"hero_to_act",False) is True and 1 in positions:
            inferred=hidden_auto_fold(self.rows,route,positions,state.street,1,
                      bb if state.street=="preflop" else state.dealer,self.rows[-1]["frame"],paid[state.street])
            if inferred is not None:
                route.append(inferred)
        if not issues:
            for prior, current in zip(STREETS,STREETS[1:]):
                old = [row for row in self.rows if row["street"]==prior and row["contributions"] is not None]
                new = next((row for row in self.rows if row["street"]==current
                            and row["contributions"] is not None),None)
                if not old or new is None:
                    continue
                active = set(positions)-{a.seat for a in route if a.kind=="fold"
                                          and STREETS.index(a.street)<=STREETS.index(prior)}
                unresolved = [a for a in pending_calls if a.street==prior]
                if len(unresolved)>1:
                    continue
                recovered = closing_call(old[-1],new,active,paid[prior])
                if recovered is None and prior=="turn" and not unresolved:
                    from .reveal246 import closing_check
                    recovered = closing_check(old,new,active,paid[prior],route,state.dealer)
                if recovered is None and not unresolved:
                    recovered = closing_big_blind_check(
                        {**old[-1],"dealt":tuple(positions)},new,active,paid[prior],bb,route,self.unit)
                if recovered is not None:
                    if unresolved:
                        observed = unresolved[0]
                        frame = int(observed.evidence.split(":")[0])
                        if observed.seat!=recovered.seat or not old[-1]["frame"]<=frame<=new["frame"]:
                            continue
                        route.remove(observed)
                        pending_calls.remove(observed)
                    insert_street_closer(route,recovered,positions,state.dealer,bb)
        for unresolved in pending_calls:
            issues.extend(gap(unresolved.evidence.split(":",2)[-1]))
        route = [replace(action,sequence=index) for index,action in enumerate(route,1)]
        if not issues:
            running = self.unit*(len(positions)+3)
            expected = running+sum(a.amount or 0 for a in route)
            if expected != state.pot and (state.street=="preflop" or not getattr(state,"hero_to_act",False)
                    or any(row.get("exclude230") for row in self.rows)):
                return gap(f"行动合计底池 {expected}，画面底池 {state.pot}")
            if tuple(paid[state.street]) != tuple(state.contributions):
                return gap("本街逐席下注与最终画面不符")
            for index, action in enumerate(route):
                route[index] = replace(action, pot_before=running)
                running += action.amount or 0
        if not issues and self.rows[-1].get("resume247"):
            from .resume247 import ResumedRoute
            result = ResumedRoute(route)
            result.resume247 = self.rows[-1]["resume247"]
            return result
        return tuple(issues+route)

    def stack_evidence(self, state, actions, positions=()):
        incomplete = self.blocked_reason or any(a.kind=="unknown" for a in actions)
        evidence=self.folded_stack_evidence(state,actions,freeze217=True)
        folded={a.seat for a in actions if a.kind=="fold"}
        if (self.hand!=state.hand_id or state.stacks is None or state.seats is None
                or state.contributions is None or len(self.rows)<3
                or self.rows[-1]["contributions"]!=state.contributions):
            return evidence
        decision=self.rows[-1]["frame"]
        for seat,(occupied,stack,wager) in enumerate(zip(state.seats,state.stacks,state.contributions),1):
            owned = occupied is True or (occupied is None and seat in positions)
            if not owned or stack is not None or seat in evidence or seat in folded:
                continue
            if "epochs230" in self.rows[-1]:
                from .effective230 import infer
                resolved = infer(self.rows,seat)
                if resolved:
                    evidence[seat]=resolved
                    continue
                if incomplete or self.rows[-1]["epochs230"]:
                    continue
            elif incomplete:
                continue
            recent=[row for row in self.rows[:-1] if row["street"]==state.street
                    and decision-6<=row["frame"]<decision and row["contributions"] is not None]
            supplement=(self.rows[-1].get("stack_supplement") or (None,)*9)[seat-1]
            if type(supplement) is int and recent:
                prior=recent[-1]
                old_direct=prior["stack_candidates"][seat-1] if prior["stack_candidates"] else None
                old_extra=(prior.get("stack_supplement") or (None,)*9)[seat-1]
                if (decision-prior["frame"]<=2 and prior["contributions"][seat-1]==wager
                        and (old_direct if old_direct is not None else old_extra)==supplement
                        and consistent(prior,seat,supplement) and consistent(self.rows[-1],seat,supplement)):
                    evidence[seat]=dict(amount=supplement,frames=[prior["frame"],decision],
                                        basis="two_confirmed_compact_stack_reads_same_wager")
                    continue
            stable=[]
            for row in reversed(recent):
                if row["contributions"][seat-1]!=wager:
                    break
                amount=row["stack_candidates"][seat-1] if row["stack_candidates"] else None
                if type(amount) is int:
                    if not consistent(row,seat,amount):
                        break
                    stable.append((row["frame"],amount))
                    if len(stable)==2:
                        break
            if (len(stable)==2 and stable[0][1]==stable[1][1]
                    and stable[0][0] == stable[1][0]+1
                    and supplement in (None, stable[0][1])):
                evidence[seat]=dict(amount=stable[0][1],frames=[stable[1][0],stable[0][0],decision],
                                   basis="same_street_unchanged_wager_stack")
        return evidence

    def folded_stack_evidence(self, state, actions, *, freeze217=False):
        """Carry only a uniquely confirmed stack at a proven, cost-free fold."""
        if self.blocked_reason or self.hand != state.hand_id or not state.stacks or any(action.kind == "unknown" for action in actions):
            return {}
        evidence = {}
        for index, action in enumerate(actions):
            seat = action.seat
            if (action.kind != "fold" or (not freeze217 and state.stacks[seat-1] is not None)
                    or any(later.seat == seat for later in actions[index+1:])):
                continue
            fold_frame = int(action.evidence.split(":", 1)[0])
            last_payment = max((int(paid.evidence.split(":")[1]) for paid in actions[:index]
                                if paid.seat == seat and paid.amount), default=-1)
            if freeze217 and any(row["frame"] < fold_frame and row.get("contributions")
                                 and (row["contributions"][seat-1] or 0)>0
                                 and row.get("stack_candidates") and row["stack_candidates"][seat-1]==0
                                 for row in self.rows):
                evidence[seat] = dict(amount=None, frames=[fold_frame], basis="prior_all_in_conflict")
                continue
            reads = [(row["frame"], row["stack_candidates"][seat-1], row["contributions"][seat-1])
                     for row in self.rows if row["street"] == action.street
                     and last_payment <= row["frame"] < fold_frame and row["contributions"] is not None
                     and row["stack_candidates"] is not None and row["stack_candidates"][seat-1] is not None]
            if (len(reads) < 2 or reads[-1][0] != reads[-2][0]+1 or fold_frame-reads[-1][0] > 3
                    or reads[-1][1:] != reads[-2][1:]):
                continue
            stack = reads[-1][1]
            if any(not consistent(row,seat,stack) for row in self.rows
                   if row["frame"] in (reads[-1][0],reads[-2][0])):
                continue
            if not freeze217 and any(row["frame"] >= fold_frame and row["stack_candidates"] is not None
                   and row["stack_candidates"][seat-1] not in (None, stack) for row in self.rows):
                continue
            evidence[seat] = dict(amount=stack, frames=[reads[-2][0], reads[-1][0], fold_frame],
                                  basis="confirmed_same_hand_stack_before_cost_free_fold")
        return evidence


def _closed_stacks217(state, positions, route, evidence):
    """Restrict folded balances to the ledger. Never trust a post-fold read.

    A legal voluntary fold implies a strictly positive unspent balance. In
    integer chips its least representative is 1. Reconstructing every debit
    plus that remainder keeps the exact debit, refund and contestable amounts
    unchanged. It cannot turn an earlier short call or short raise into a
    legal all-in. The original observations stay available for audit.
    """
    if not state.stacks or len(state.stacks)!=9 or not route:
        return state, {}
    folded = participants215(state, positions, route)["folded"]
    frozen = {}
    balances = list(state.stacks)
    for seat in folded:
        action = next(a for a in route if a.seat==seat and a.kind=="fold")
        if seat==1 or not action.evidence:
            continue
        old = evidence.get(seat,{})
        if old.get("basis") == "prior_all_in_conflict":
            record = dict(old, exact=False)
        elif (old.get("basis")=="confirmed_same_hand_stack_before_cost_free_fold"
              and type(old.get("amount")) is int and old["amount"]>0):
            record = dict(old, exact=True)
        else:
            record = dict(basis="fold_positive_lower_bound", amount=1, exact=False)
        balances[seat-1] = record["amount"]
        frozen[str(seat)] = dict(record, fold=action.evidence)
    return replace(state, stacks=tuple(balances)), frozen


_GENERIC216 = {"PLAYER_ID_NOT_FOUND", "NO_MATCHING_GAME", "NO_PRIOR_PROVABLE_RECORDS", "LOOKUP_ERROR"}


def _panel_profiles216(identities, positions, route):
    """Seat numbers own actions. Names only select optional history.

    A folded player's correction must not remove a live opponent's profile,
    even if both panel names now point to the same database entry. Non-dealt
    players may still supply the existing eight-player qualification proof.
    """
    folded = {a.seat for a in route if a.kind == "fold"}
    rows = {seat: row for seat, row in enumerate(identities, 1)
            if row.name and type(row.player) is int and row.player > 0}
    live = set(positions) - folded
    counts = Counter(row.player for seat, row in rows.items() if seat in live)
    all_counts = Counter(row.player for seat, row in rows.items() if seat not in folded)
    conflicts = {seat for seat, row in rows.items() if seat not in folded
                 and (counts if seat in live else all_counts)[row.player] > 1}
    lineup = {seat: row for seat, row in rows.items() if seat not in conflicts | folded}
    return lineup, conflicts, folded, {str(s): row.player for s, row in rows.items()}


class LiveG54:
    def __init__(self, history, blinds, game, bundle=None):
        self.history = Path(history)
        self.blinds = list(map(int, blinds.split("/")))
        self.game = game
        self.strategy, self.contexts = None, {}
        if bundle is not None:
            bundle = Path(bundle).resolve()
            config = json.loads(bundle.read_text(encoding="utf-8"))
            if config.get("data_class") != "VERIFIED":
                raise ValueError("Live G5.4 requires VERIFIED solver inputs")
            self.strategy = SQLiteStrategyLookup(bundle.parent / config["strategy_db"])
            for item in config["decisions"]:
                key = (item["source_sha256"], item["frame"])
                if key in self.contexts:
                    raise ValueError("Duplicate G5.4 frame in reviewed context")
                self.contexts[key] = item
        self._round_direct = None
        self.profile_snapshot = HandProfileSnapshot()
        self._profiles = lru_cache(maxsize=1)(self._load_profiles)

    def _load_profiles(self, players, cutoff, source):
        mode = "classic_squid" if self.game == "classic-squid" else "standard"
        return history_by_id(self.history, players, (*self.blinds, mode), cutoff, source,
                             connection=self.profile_snapshot.db,
                              sizing76=bool(getattr(self,"boundary146",None))) if players else {}

    def reset_profiles(self):
        self._round_direct = None
        self._profiles.cache_clear()

    def evaluate(self, state, *, tracker, route, positions, identities, source, frame, log_path,
                 timestamp=None, source_basis="capture_frame_sha256", scope=None, switches=(True, True), folded_stacks=None,
                 observation=None):
        if state.hero_to_act is not True:
            return None
        panel_stacks = state.stacks
        folded_stacks = folded_stacks or {}
        if panel_stacks is not None and folded_stacks:
            state = replace(state, stacks=tuple(
                folded_stacks[seat]["amount"] if value is None and seat in folded_stacks else value
                for seat, value in enumerate(panel_stacks, 1)))
        position = dict(positions)
        resume247 = getattr(route,"resume247",None)
        route = tuple(route)
        state, frozen217 = _closed_stacks217(state, position, route, folded_stacks)
        lineup, conflicts, folded, panel_ids = _panel_profiles216(identities, position, route)
        stamp = timestamp or datetime.now(timezone.utc)
        source_key = source if source_basis == "original_video_sha256" else scope
        key = (source_key,state.table_id,state.hand_id)
        boundary=getattr(self,"boundary146",None)
        horizon=boundary[1] if boundary and key==boundary[0] and boundary[1]<stamp else stamp
        if state.hand_id is not None and self.profile_snapshot.key != key and self.history.is_file():
            self.profile_snapshot.pin(self.history,key,horizon.isoformat())
            self._profiles.cache_clear()
        cutoff = self.profile_snapshot.cutoff or stamp.isoformat()
        profiles = self._profiles(tuple(sorted({row.player for row in lineup.values()})), cutoff,
                                  source if source_basis == "original_video_sha256" else None)
        evidence = {str(seat): dict(profiles.get(row.player, {"status":"PLAYER_ID_NOT_FOUND"}), player_id=row.player)
                    if seat in lineup else {"status": "FOLDED_NO_PROFILE" if seat in folded else
                                            "IDENTITY_CONFLICT" if seat in conflicts else "IDENTITY_UNCONFIRMED"}
                    for seat, row in ((seat, lineup.get(seat)) for seat in sorted(set(positions) | set(lineup) | conflicts))
                    if seat != 1}
        route = tuple(RouteAction(e.street, e.seat, e.kind, e.amount, e.pot_before,
                                  e.evidence, e.sequence or index)
                      for index, e in enumerate(route, 1))
        dealt = set(position)
        if not dealt or 1 not in dealt:
            dealt = set()
        table = state.table_id or "capture:" + (scope or source[:16])
        replay = dict(hand_id=state.hand_id, table_id=table, state_version=state.revision,
                      source_sha256=source, source_basis=source_basis, frame=frame,
                      timestamp=stamp.isoformat(), hero_seat=1,
                      position=position.get(1), data_class="VERIFIED", game_type="NLHE",
                      rules_status="UNVERIFIED", blinds=self.blinds, ante=self.blinds[0],
                      chip_unit="chips", rake_rate_bps=300, rake_cap=3*self.blinds[1],
                      observed_panel_stacks=panel_stacks, folded_stack_evidence=folded_stacks,
                      folded217=frozen217,
                      game=self.game, observed_squid=dict(remaining=state.squid_remaining,
                                                         ownership=state.squid_owners),
                      panel_ids216=panel_ids,
                      reviewed_player_ids={str(seat): row.player for seat, row in lineup.items()
                                           if seat == 1 or seat not in position
                                           or evidence[str(seat)]["status"] not in _GENERIC216},
                      profile_snapshot=self.profile_snapshot.metadata() if self.profile_snapshot.db is not None else None,
                      history_evidence=evidence, panel_route=[asdict(e) for e in route],
                      range_conditioning=dict(profile=switches[0], route=switches[1]),
                      range_policy_guard={"alternatives": []},
                      strategy_context_status="VERIFIED_SOLVER_CONTEXT_UNAVAILABLE")
        if (resume247 and observation and resume247["frame"]==state.evidence==observation.frame_id
                and resume247["capture_ns"]==observation.capture_ns):
            replay["resume247"] = dict(resume247)
        if getattr(state,"sources219",()):
            replay["locks219"] = {key:dict(source_frame=source_frame,
                raw=asdict(observation.fields[key]) if observation and key in observation.fields else None)
                for key,source_frame in state.sources219}
        if folded_stacks and state.stacks and state.contributions:
            from .effective230 import effective
            replay["effective230"] = effective(state, dealt, folded)
        if (self.game == "classic-squid" and observation is not None
                and state.evidence == observation.frame_id):
            # Evidence is for replay audits only. The ledger uses the tracker's accepted count.
            raw = observation.fields.get("squid.remaining", Field(reason="field_missing"))
            replay["squid_counter_evidence"] = dict(
                frame=frame, calibration=observation.calibration_id,
                accepted=state.squid_remaining, raw=asdict(raw),
                hero_badge=asdict(observation.fields.get("squid.seat.1", Field(reason="field_missing"))))
            if getattr(getattr(tracker, "dynamic164", None), "panel_names", False):
                # Preserve the actual observation separately from the round proof.
                replay["squid_counter_evidence"]["badges218"] = {
                    str(i): asdict(observation.fields.get(f"squid.seat.{i}", Field(reason="field_missing")))
                    for i in range(1,10)}
            audit = getattr(tracker, "squid_evidence86", None)
            if (audit and audit.get("frame") == state.evidence and audit.get("hand") == state.hand_id
                    and tuple(audit["owners"]) == tuple(state.squid_owners or ())
                    and audit.get("remaining") == state.squid_remaining):
                replay["squid_evidence86"] = audit
        native = {key: getattr(state, key) for key in STATE_FIELDS}
        native["table_id"] = table
        native["actor"] = 1 if state.actor in (None, 1) else state.actor
        data = TableState(**native)
        if self.blinds not in ([3,6],[2,4]):
            # Let the native engine report RULE_NOT_VERIFIED using the actual blind units.
            pass
        elif (not dealt or len(dealt) < 2 or state.dealer not in dealt or any(
                state.stacks is None or state.stacks[seat-1] is None for seat in dealt)):
            missing = [seat for seat in sorted(dealt) if state.stacks is None or state.stacks[seat-1] is None]
            reasons = []
            if len(dealt)<2 or state.dealer not in dealt:
                reasons.append(f"dealt positions/dealer (confirmed seats {sorted(dealt)}, dealer {state.dealer})")
            if missing:
                reasons.append(f"stacks at seats {missing}")
            replay["binding_error"] = "Unconfirmed " + "; ".join(reasons)
        else:
            audit = {}
            replay.update(self._ledger(state, tracker, route, dealt, self.blinds[0], audit=audit))
            if "history243" in audit and "binding_error" not in replay:
                # Decision-only projection. Never rewrite the panel observation or the tracker.
                data = replace(data, pot=audit["expected_pot"])
                replay["history243"] = audit["history243"]
            replay["action_reconciliation87"] = dict(
                audit, status="blocked" if "binding_error" in replay else "balanced",
                reason=replay.get("binding_error"))
        if self.blinds in ([3,6],[2,4]):
            # Main-pot betting rules and squid EV rules have separate verification.
            replay["rules_status"] = "VERIFIED"
            order = [state.dealer, *after(state.dealer, dealt)[:-1]] if state.dealer in dealt else []
            replay["legal_rule_profile"] = dict(
                status="VERIFIED", source=f"Poker AI Pro {self.blinds[0]}/{self.blinds[1]}/{self.blinds[0]} NLHE and captured clockwise seats",
                variant=f"NLHE_{self.blinds[0]}_{self.blinds[1]}_{self.blinds[0]}_CUMULATIVE", short_open_rule="FULL_INCREMENT",
                fold_without_wager=True, clockwise_dealt_seats=order)
        if self.game == "classic-squid":
            from .participation86 import capture
            self._round_direct = capture(self._round_direct, state, replay, observation, lineup, dealt,
                                         panel_tracker=getattr(tracker,"dynamic164",None))
            from .dynamic_ev165 import capture as bind_round
            def exact_candidate():
                candidate = self.contexts.get((source, frame))
                return (candidate and candidate.get("game") == self.game
                        and candidate.get("blinds") == self.blinds)
            eligible = ("history243" not in replay and self.strategy is not None and self.blinds == [3, 6] and not replay.get("binding_error")
                        and all(entry["exact"] for entry in frozen217.values()))
            bind_round(data, tracker, replay, observation, dealt,
                       exact_candidate=exact_candidate if eligible else None)
            replay["squid_rules_status"] = "UNVERIFIED"
            replay["squid_payment_rule"] = dict(
                status="USER_CONFIRMED", timing="round_end", payer="sole_player_without_squid",
                recipients="players_with_squid", amount_per_recipient=6, unit="BB")
            replay["squid_rules_issue"] = "主池独赢且未持有者获鱼，平分不发。最后一人向每位持有者支付6BB。剩余数、续局模型和抽水假设需按本手核对。"
        # The handoff contains research rows only. A formal adapter must bind exact verified
        # strategy, ranges and EV inputs before a recommendation is authorized.
        if "history243" in replay:
            supplied = None
            replay["strategy_context_status"] = "HISTORICAL_POT_SIMULATION_ONLY"
        elif any(not e["exact"] for e in frozen217.values()):
            supplied = None
            replay["strategy_context_status"] = "FOLDED_BALANCE_NOT_EXACT"
        else:
            supplied = None if "dynamic164" in replay or self.strategy is None else self.contexts.get((source, frame))
        if (supplied is not None and supplied.get("game") == self.game and supplied.get("blinds") == self.blinds
                and self.blinds == [3, 6]):
            rules = supplied.get("legal_rule_profile") or {}
            current = replay["legal_rule_profile"]
            variant = RULE_ID if self.game == "classic-squid" else "NONE"
            checked = ("status", "variant", "short_open_rule", "fold_without_wager", "clockwise_dealt_seats")
            settlement = supplied.get("ev_context", {}).get("settlement")
            if (not rules.get("source") or any(rules.get(k) != current[k] for k in checked)
                    or (rules.get("rake_percent"), rules.get("rake_cap"), rules.get("squid_rules")) != (3, 18, variant)
                    or (settlement is not None and rules.get("settlement_sha256") != digest(encode(settlement)))):
                replay["strategy_context_status"] = "SUPPLIED_MODEL_RULE_CONFLICT"
            else:
                for key in ("strategy_context", "equity_context", "ev_context", "exploit_context", "squid_round_id", "range_policy_guard"):
                    if key in supplied:
                        replay[key] = supplied[key]
                replay["legal_rule_profile"] = rules
                replay["strategy_context_status"] = "EXACT_FRAME_CONTEXT_SUPPLIED"
                if variant != "NONE":
                    replay["squid_rules_status"] = "REVIEWED_MODEL_SUPPLIED"
                    replay.pop("squid_rules_issue",None)
        lookup = self.strategy if replay["strategy_context_status"] == "EXACT_FRAME_CONTEXT_SUPPLIED" else None
        if (self.game == "classic-squid" and observation is not None
                and "dynamic164" not in replay and data.squid_owners and data.squid_owners[0] is None and len(dealt)==9
                and "squid_evidence86" in replay and not replay.get("binding_error")):
            from .squid_proof101 import capture as capture_badge
            if observation.frame_id != f"{observation.source_id}:{frame}":
                # The recording can start after the desktop reader. Bind the
                # two counters explicitly instead of equating their indices.
                replay["squid_counter_evidence"].update(capture_frame_id=observation.frame_id,
                                                          capture_ns=observation.capture_ns)
            replay = capture_badge(data,replay,observation,dealt)
        replay["participants215"] = decision_snapshot(data, dealt, route, replay)
        result = DecisionEngine(log_path, strategy_lookup=lookup,
                                strategy_mode="VERIFIED").evaluate(data, replay=replay, limits=derive_limits)
        if getattr(tracker,"panel_folds",False) and result.get("input_snapshot"):
            from .offline_review.conservative231 import capture
            proof=capture(result,state,observation,dealt)
            if proof:
                result["conservative231"]=proof
        return result

    @staticmethod
    def _ledger(state, tracker, route, dealt, unit=3, *, audit=None):
        sb, bb = blind_seats(state.dealer,dealt)
        if audit is None:
            audit = {}
        running = unit*(len(dealt)+3)
        audit.update(ante_total=unit*len(dealt), blinds=[[sb,unit],[bb,2*unit]],
                     displayed_pot=state.pot, streets=[], expected_pot=None, difference=None)
        unresolved = next((e for e in route if e.kind == "unknown"), None)
        if unresolved is not None:
            return {"binding_error": "Action order unverified: " + (unresolved.evidence or "missing evidence")}
        active = set(participants215(state, dealt, route)["contenders"])
        from copy import copy
        reconciled = copy(tracker)
        reconciled.balanced = tracker.balanced.copy()
        for event in route:
            if not (event.evidence or "").endswith(":closing_call_at_street_change"):
                continue
            if (event.street not in reconciled.balanced or event.seat not in dealt
                    or event.kind!="call" or type(event.amount) is not int or event.amount <= 0):
                return {"binding_error": "Street closing payment lacks original evidence"}
            amounts, stacks = reconciled.balanced[event.street]
            corrected = list(amounts)
            corrected[event.seat-1] += event.amount
            reconciled.balanced[event.street] = tuple(corrected), stacks
        tracker = reconciled
        ledger = observed_ledger(tracker, state, {seat-1 for seat in active})
        if state.street not in STREETS:
            return {"binding_error": "Unconfirmed street"}
        streets = STREETS[:STREETS.index(state.street)+1]
        history_ok = (len(streets)>1 and getattr(state,"hero_to_act",False) is True and 1 in active
                      and not getattr(state,"money_conflict",None)
                      and state.stacks and state.contributions and type(state.pot) is int
                      and tracker.collected.get("preflop")==unit*len(dealt)
                      and all(s in tracker.balanced and type(tracker.collected.get(s)) is int
                              and tracker.collected[s]>=unit*len(dealt)
                              and len(tracker.balanced[s][0])==9
                              and all(type(v) is int and v>=0 for v in tracker.balanced[s][0])
                              for s in streets)
                      and state.pot==tracker.collected[state.street]+sum(state.contributions))
        if ledger is None and not history_ok:
            if getattr(state,"money_conflict",None):
                return {"binding_error": state.money_conflict}
            missing = [name for name, amount in (("total pot",state.pot),("seat wager readings",state.contributions),
                                                 ("stacks",state.stacks)) if amount is None]
            if missing:
                return {"binding_error": "Unconfirmed: " + ", ".join(missing)}
            collected = tracker.collected.get("preflop")
            if collected is None:
                return {"binding_error": "Missing preflop collected pot"}
            totals = 0
            for street in STREETS[:STREETS.index(state.street)+1]:
                actual = tracker.collected.get(street)
                expected = collected+totals
                if street not in tracker.balanced or actual!=expected:
                    return {"binding_error": f"{street}: collected pot {actual}, expected {expected}"}
                totals += sum(tracker.balanced[street][0])
            return {"binding_error": f"Displayed pot {state.pot}, reconciled pot {collected+totals}"}
        if ledger is not None and ledger.ante != unit*len(dealt):
            return {"binding_error": f"Preflop antes {ledger.ante}, expected {unit*len(dealt)}"}
        entries, ids = [], []
        committed = {street: [0]*9 for street in STREETS}
        committed["preflop"][sb-1], committed["preflop"][bb-1] = unit, 2*unit
        for index, e in enumerate(route):
            if e.street not in committed or e.seat not in dealt or not e.evidence:
                return {"binding_error": "Action is missing its original seat or frame evidence"}
            if e.pot_before is not None and (type(e.pot_before) is not int or e.pot_before != running):
                return {"binding_error": f"Action {index}: pre-action pot {e.pot_before}, expected {running}"}
            if e.kind in ("check", "fold") and (e.amount is None or type(e.amount) is int and e.amount == 0):
                entries.append(dict(street=e.street, seat=e.seat, kind=e.kind))
            elif e.kind in ("bet", "call", "raise") and type(e.amount) is int and e.amount > 0:
                running += e.amount
                committed[e.street][e.seat-1] += e.amount
                entries.append(dict(street=e.street, seat=e.seat, kind="wager",
                                    amount=e.amount, semantics="incremental"))
            else:
                return {"binding_error": "Unsupported or unverified action or amount"}
            ids.append(f"{index}:{e.evidence}")
        audit.update(action_total=running-unit*(len(dealt)+3), expected_pot=running,
                     difference=state.pot-running)
        differences = []
        base = unit*len(dealt)
        for street in streets:
            observed_bets = tracker.balanced[street][0]
            audit["streets"].append(dict(street=street, collected=tracker.collected[street],
                                         observed=list(observed_bets), expected=committed[street]))
            if tracker.collected[street]!=base:
                differences.append(dict(street=street, observed_base=tracker.collected[street], route_base=base))
            base += sum(committed[street])
            for seat, (route_amount, observed) in enumerate(zip(committed[street],observed_bets),1):
                if route_amount!=observed:
                    if (history_ok and street!=state.street and seat not in active and
                            any(e.kind=="fold" and e.seat==seat and e.street==street for e in route)):
                        differences.append(dict(street=street, folded_seat=seat, observed=observed, route=route_amount))
                        continue
                    return {"binding_error": f"{street} seat {seat}: route {route_amount}, observed {observed}"}
        if (tuple(committed[state.street]) != tuple(state.contributions)
                or (state.pot!=running or differences) and not history_ok):
            return {"binding_error": "Decision wagers or pot disagree with the reconstructed actions"}
        if differences:
            audit["history243"] = dict(simulation_only=True, displayed=state.pot, route=running,
                                       differences=differences)
        return dict(stacks={str(seat): state.stacks[seat-1]+sum(committed[s][seat-1] for s in streets)+unit for seat in dealt},
                    small_blind=sb, big_blind=bb, actions=entries, event_ids=ids)
