"""P1 offline decision boundary reusing Poker AI Pro's immutable state and ledger."""
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from threading import Event, Lock
from time import monotonic_ns, perf_counter_ns
from uuid import uuid4

from poker_ai_pro.g54.strategy.sqlite_lookup import StrategyIntegrityError, StrategyNotFound
from poker_ai_pro.g54.poker_math.equity import EquityCancelled
from poker_ai_pro.g54.range_equity import RangeUnavailable, evaluate_equity
from poker_ai_pro.g54.ev_pipeline import EVIncomplete, evaluate_ev
from poker_ai_pro.g54.exploit import FusionUnavailable, evaluate_fusion
from poker_ai_pro.g54.final_decision import finalize
from poker_ai_pro.g54.policy_guard import guard_ranges
from poker_ai_pro.g54.decision_timing import BUDGET_NS
from poker_ai_pro.g54.state import TableState, STREETS
from poker_ai_pro.g54.poker_math.cards import validate_cards
from poker_ai_pro.g54.poker_math.ledger import Action, build_ledger, chips, seat_number
from poker_ai_pro.g54.offline_review.readiness import bind_ledger


class DecisionStatus(StrEnum):
    READY="READY"
    STATE_INVALID="STATE_INVALID"
    STATE_INCOMPLETE="STATE_INCOMPLETE"
    LEDGER_NOT_READY="LEDGER_NOT_READY"
    CHIP_CONSERVATION_FAILED="CHIP_CONSERVATION_FAILED"
    ILLEGAL_ACTION="ILLEGAL_ACTION"
    STRATEGY_NODE_NOT_FOUND="STRATEGY_NODE_NOT_FOUND"
    STRATEGY_MATCHED_INCOMPLETE="STRATEGY_MATCHED_INCOMPLETE"
    STRATEGY_INVALID="STRATEGY_INVALID"
    EQUITY_COMPLETE_INCOMPLETE="EQUITY_COMPLETE_INCOMPLETE"
    EQUITY_NOT_READY="EQUITY_NOT_READY"
    EV_COMPARISON_COMPLETE="EV_COMPARISON_COMPLETE"
    EV_NOT_EXECUTED="EV_NOT_EXECUTED"
    BRANCH_INCOMPLETE="BRANCH_INCOMPLETE"
    CALCULATION_TIMEOUT="CALCULATION_TIMEOUT"
    CALCULATION_CANCELLED="CALCULATION_CANCELLED"
    STALE_RESULT="STALE_RESULT"
    DECISION_READY="DECISION_READY"
    LOG_WRITE_FAILED="LOG_WRITE_FAILED"
    RULE_NOT_VERIFIED="RULE_NOT_VERIFIED"


class Rejected(ValueError):
    def __init__(self, status, source, reason):
        super().__init__(reason)
        self.status, self.source = status, source


def _reject(status, source, reason):
    raise Rejected(status, source, reason)


def _fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ActionLimits:
    """Exact verified permissions. Amounts are target street totals, in chips."""
    source: str
    allowed: tuple
    minimum_target: int | None = None
    maximum_target: int | None = None
    step: int = 1


@dataclass(frozen=True)
class BoundInput:
    state: TableState
    ledger: object
    snapshot: object
    hero_seat: int
    position: str
    provenance: dict


def bind_input(state, replay, *, timing=None):
    if not isinstance(state, TableState):
        _reject(DecisionStatus.STATE_INVALID,"TableState","Expected native TableState")
    if replay.get("binding_error"):
        _reject(DecisionStatus.STATE_INCOMPLETE,"Replay",replay["binding_error"])
    required = ("hand_id","table_id","hero_to_act","hero_cards","visible_cards",
                "contributions","stacks","seats","pot")
    missing = [name for name in required if getattr(state,name) is None]
    if not state.hero_cards and "hero_cards" not in missing:
        missing.append("hero_cards")
    if state.revision < 1:
        missing.append("revision")
    if missing or not state.hand_id or not state.table_id:
        _reject(DecisionStatus.STATE_INCOMPLETE,"TableState",
                "Missing verified state fields: " + ", ".join(missing or ["hand_id/table_id"]))
    if len(state.hero_cards)!=2 or STREETS.get(len(state.visible_cards))!=state.street:
        _reject(DecisionStatus.STATE_INVALID,"TableState","Card count and street disagree")
    validate_cards(tuple(state.hero_cards)+tuple(state.visible_cards))
    if any(len(v)!=9 for v in (state.contributions,state.stacks,state.seats)):
        _reject(DecisionStatus.STATE_INVALID,"TableState","Expected nine seat slots")
    chips(state.pot,"pot")
    for contribution in state.contributions:
        chips(contribution,"contribution")
    for stack in state.stacks:
        if stack is not None:
            chips(stack,"stack")
    h=seat_number(replay["hero_seat"])
    if not state.hero_to_act or state.actor != h:
        _reject(DecisionStatus.ILLEGAL_ACTION,"TableState","Hero is not the current actor")
    if replay.get("data_class") not in {"DEMO","RESEARCH","VERIFIED"}:
        _reject(DecisionStatus.STATE_INCOMPLETE,"TableState","Missing data classification")
    blinds=replay.get("blinds")
    profile=replay.get("legal_rule_profile") or {}
    if (replay.get("rules_status")!="VERIFIED" or replay.get("game_type")!="NLHE"
            or blinds not in ([3,6],[2,4]) or any(type(v) is not int for v in blinds)
            or type(replay.get("ante")) is not int or replay["ante"]!=blinds[0]
            or not isinstance(profile,dict)
            or (blinds==[2,4] and (profile.get("status")!="VERIFIED"
                                  or profile.get("variant")!="NLHE_2_4_2_CUMULATIVE"))
            or (blinds==[3,6] and profile.get("variant")=="NLHE_2_4_2_CUMULATIVE")):
        _reject(DecisionStatus.RULE_NOT_VERIFIED,"TableState","Verified 3/6/3 or 2/4/2 NLHE rules required")
    if (not re.fullmatch("[0-9a-f]{64}",replay.get("source_sha256",""))
            or type(replay.get("frame")) is not int or replay["frame"]<0
            or not replay.get("timestamp") or not replay.get("position")):
        _reject(DecisionStatus.STATE_INCOMPLETE,"TableState","Incomplete replay source")
    if replay.get("hand_id")!=state.hand_id or replay.get("table_id")!=state.table_id or replay.get("state_version")!=state.revision:
        _reject(DecisionStatus.STALE_RESULT,"TableState","Replay evidence is for a different state")
    if datetime.fromisoformat(replay["timestamp"]).utcoffset() is None:
        _reject(DecisionStatus.STATE_INCOMPLETE,"TableState","Timestamp timezone required")
    if timing:
        timing.mark("ledger_started")
    try:
        start={int(seat): stack for seat,stack in replay["stacks"].items()}
        events=replay["actions"]
        ids=replay["event_ids"]
        if len(ids)!=len(events) or any(not isinstance(i,str) or not i.strip() for i in ids) or len(set(ids))!=len(ids):
            raise ValueError("Invalid or duplicate event ID")
        ledger=build_ledger(start,replay["small_blind"],replay["big_blind"],tuple(Action(**entry) for entry in events),big_blind=blinds[1])
        if ledger.unresolved!=("action_not_closed",):
            raise ValueError(str(ledger.unresolved))
        for seat, proof in replay.get("folded217",{}).items():
            s = int(seat)
            if (s not in ledger.dealt or s in ledger.active or s==h
                    or state.stacks[s-1]!=proof["amount"] or not proof["fold"]
                    or not any(a["kind"]=="fold" and a["seat"]==s and a["evidence"]==proof["fold"]
                               for a in replay["panel_route"])
                    or (proof["exact"] is not True and
                        (proof["basis"]!="fold_positive_lower_bound" or proof["amount"]!=1))
                    or (proof["exact"] is True and
                        proof["basis"]!="confirmed_same_hand_stack_before_cost_free_fold")):
                raise ValueError("Folded balance has no matching closed seat")
        bound=bind_ledger(replay,state,ledger,start)
    except (ValueError,TypeError,KeyError,IndexError) as exc:
        _reject(DecisionStatus.LEDGER_NOT_READY,"ChipLedger",str(exc))
    if bound is None or bound.pot<0 or sum(dict(bound.remaining).values())+bound.pot!=sum(start.values()):
        _reject(DecisionStatus.CHIP_CONSERVATION_FAILED,"ChipLedger","Replay and state balances do not reconcile")
    if any(state.stacks[s-1] is None for s in ledger.dealt):
        _reject(DecisionStatus.STATE_INCOMPLETE,"TableState","Missing seat stack")
    result=BoundInput(state,ledger,bound,h,replay["position"],replay)
    if blinds==[2,4]:
        from .p1_rules import verify_profile
        verify_profile(result)
    return result


def replay_snapshots(frames):
    """Replay ordered, independently sourced snapshots without mutating TableState."""
    previous = None
    for state, data in frames:
        bound = bind_input(state, data)
        if previous is not None:
            if (state.hand_id, state.table_id) != (previous.state.hand_id, previous.state.table_id):
                raise ValueError("Replay requires one hand and table")
            if state.revision <= previous.state.revision:
                raise ValueError("Replay revision did not increase")
            expected = previous.snapshot.event_ids
            if bound.snapshot.event_ids[:len(expected)] != expected:
                raise ValueError("Replay changed a previously verified event ID")
            old_actions = previous.provenance["actions"]
            if data["actions"][:len(old_actions)] != old_actions:
                raise ValueError("Replay rewrote a previously verified action")
        previous = bound
        yield bound


def terminal_balances(ledger, settlement, starting_stacks):
    """Check a terminal posting from the existing settlement engine."""
    if (not ledger.closed or ledger.unresolved or settlement.unresolved
            or settlement.payouts is None or settlement.rake_total is None):
        _reject(DecisionStatus.LEDGER_NOT_READY,"ChipLedger","Unknown or incomplete terminal settlement")
    if set(starting_stacks) != set(ledger.dealt):
        _reject(DecisionStatus.STATE_INVALID,"ChipLedger","Starting roster differs from ledger")
    paid=ledger.balances("ante","blind","wager")
    refunds=ledger.balances("refund")
    payouts=dict(settlement.payouts)
    if (len(payouts)!=len(settlement.payouts) or set(payouts)-set(ledger.dealt)
            or dict(settlement.refunds)!={k:v for k,v in refunds.items() if v}
            or sum(paid.values())!=settlement.total_in
            or settlement.gross_residual!=0 or settlement.net_residual!=0):
        _reject(DecisionStatus.CHIP_CONSERVATION_FAILED,"ChipLedger","Terminal postings do not match ledger")
    balances={s:chips(starting_stacks[s])-paid[s]+refunds[s]+payouts.get(s,0) for s in ledger.dealt}
    if min(balances.values())<0 or sum(starting_stacks.values())!=sum(balances.values())+settlement.rake_total:
        _reject(DecisionStatus.CHIP_CONSERVATION_FAILED,"ChipLedger","Final poker chips do not conserve")
    return balances


class LegalActionEngine:
    def generate(self,bound,limits):
        all_types={"FOLD","CHECK","CALL","BET","RAISE","ALL_IN"}
        if not limits or not limits.source or not limits.allowed or set(limits.allowed)-all_types or len(set(limits.allowed))!=len(limits.allowed):
            _reject(DecisionStatus.STATE_INCOMPLETE,"LegalActionEngine","Verified legal permissions required")
        seat=bound.hero_seat
        stack=dict(bound.snapshot.remaining)[seat]
        if len(bound.snapshot.active)<2 or seat not in bound.snapshot.active or stack<=0:
            _reject(DecisionStatus.ILLEGAL_ACTION,"LegalActionEngine","Actor already folded or all-in")
        chips(limits.step,"step",1)
        commit=bound.snapshot.street_contributions[seat-1]
        high=max(bound.snapshot.street_contributions)
        due=high-commit
        out=[]
        for kind in limits.allowed:
            if kind=="FOLD":
                lo=hi=commit
            elif kind=="CHECK" and not due:
                lo=hi=commit
            elif kind=="CALL" and due:
                lo=hi=commit+min(stack,due)
            elif kind in {"BET","RAISE"} and (kind=="BET")== (high==0):
                if limits.minimum_target is None or limits.maximum_target is None:
                    _reject(DecisionStatus.STATE_INCOMPLETE,"LegalActionEngine","Missing sizing bounds")
                lo,hi=chips(limits.minimum_target),chips(limits.maximum_target)
                if not high<lo<=hi<=commit+stack or (hi-lo)%limits.step:
                    _reject(DecisionStatus.ILLEGAL_ACTION,"LegalActionEngine","Invalid authorized sizing bounds")
            elif kind=="ALL_IN":
                lo=hi=commit+stack
                if lo>high and (limits.maximum_target is None or lo>limits.maximum_target):
                    _reject(DecisionStatus.ILLEGAL_ACTION,"LegalActionEngine","All-in exceeds verified authorization")
            else:
                _reject(DecisionStatus.ILLEGAL_ACTION,"LegalActionEngine","Permission contradicts current wager")
            out.append(dict(action_id=kind,action_type=kind,min_amount=lo,max_amount=hi,
                            target_amount=lo if lo==hi else None,additional_cost=lo-commit if lo==hi else None,
                            increment_range=[lo-commit,hi-commit],step=limits.step,is_all_in=(lo==hi==commit+stack),
                            legality_status="VERIFIED",rejection_reason=None))
        return out

    def validate(self,action,target):
        if (type(target) is not int or not action["min_amount"]<=target<=action["max_amount"]
                or (target-action["min_amount"])%action["step"]):
            _reject(DecisionStatus.ILLEGAL_ACTION,"LegalActionEngine","Amount outside verified action interval")


@dataclass(frozen=True)
class Task:
    hand_id: str
    state_version: int
    deadline_ns: int
    cancellation_token: Event
    start_ns: int
    task_id: str

    @classmethod
    def start(cls,state,deadline_ns):
        return cls(state.hand_id,state.revision,deadline_ns,Event(),monotonic_ns(),uuid4().hex)


class DecisionEngine:
    def __init__(self, log_path, *, strategy_lookup=None, strategy_mode="VERIFIED"):
        self.log_path=Path(log_path)
        self.strategy_lookup=strategy_lookup
        self.strategy_mode=strategy_mode
        self._lock=Lock()
        self._finished=set()
        self.exploit_log=self.log_path.with_name(self.log_path.name+".exploit.jsonl")

    def _exploit_history(self,scope,now,guard):
        seen={}
        with self._lock:
            try:
                stream=self.exploit_log.open(encoding="utf-8")
            except FileNotFoundError:
                return []
            with stream:
                for index,line in enumerate(stream):
                    if index%32==0:
                        guard()
                    row=json.loads(line)
                    if row["scope"]==scope and row["hand_index"]<now:
                        seen.setdefault(row["hand_index"],row)
        return [seen[i] for i in sorted(seen)]

    def evaluate(self,state,*,replay,limits=None,task=None,current_state=None,timing=None):
        began=perf_counter_ns()
        deadline_ns=min(task.deadline_ns, task.start_ns+BUDGET_NS) if task else monotonic_ns()+BUDGET_NS
        result=dict(decision_id=uuid4().hex,hand_id=getattr(state,"hand_id",None),
                    timestamp=replay.get("timestamp"),state_version=getattr(state,"revision",None),
                    task_id=task.task_id if task else None,legal_actions=[],ledger_status="NOT_EXECUTED",
                    strategy_source="UNKNOWN",strategy_version="UNKNOWN",range_status="NOT_EXECUTED",
                    equity_status="NOT_EXECUTED",
                    ev_status="NOT_EXECUTED",fusion_status="EV_INCOMPLETE",selected_action=None,selected_amount=None,confidence=None,
                    input_snapshot=None,input_snapshot_hash=None,data_class=replay.get("data_class","UNKNOWN"))
        stages={}
        mark=timing.mark if timing else lambda stage: None
        selected_strategy=None
        bound=None
        def guard():
            if task and task.cancellation_token.is_set():
                _reject(DecisionStatus.CALCULATION_CANCELLED,"Task","Task cancelled")
            if monotonic_ns()>=deadline_ns:
                _reject(DecisionStatus.CALCULATION_TIMEOUT,"Task","Deadline expired")
            live=current_state() if current_state else state
            if (live.hand_id,live.revision)!=(state.hand_id,state.revision) or (task and (task.hand_id,task.state_version)!=(state.hand_id,state.revision)):
                _reject(DecisionStatus.STALE_RESULT,"Task","Result is for an obsolete state")
        try:
            input_snapshot=dict(state=asdict(state),replay=replay,limits=asdict(limits) if isinstance(limits,ActionLimits) else None)
            result.update(input_snapshot=input_snapshot,input_snapshot_hash=_fingerprint(input_snapshot))
            guard()
            t=perf_counter_ns()
            bound=bind_input(state,replay,timing=timing)
            mark("T3")
            stages["state_ledger_ms"]=(perf_counter_ns()-t)/1e6
            result["ledger_status"]="READY"
            if timing:
                timing.bind_attempt(result)
            t=perf_counter_ns()
            mark("legal_started")
            authorized = limits(bound) if callable(limits) else limits
            result["legal_actions"]=LegalActionEngine().generate(bound,authorized)
            mark("T4")
            stages["legal_actions_ms"]=(perf_counter_ns()-t)/1e6
            guard()
            if (replay.get("blinds")!=[3,6] or self.strategy_lookup is None or replay.get("data_class") != self.strategy_mode
                    or any(p["exact"] is not True for p in replay.get("folded217",{}).values())):
                _reject(DecisionStatus.STRATEGY_NODE_NOT_FOUND,"Strategy","No configured source in this decision namespace")
            t=perf_counter_ns()
            try:
                mark("strategy_started")
                selected_strategy=self.strategy_lookup.for_decision(
                    bound,result["legal_actions"],check=guard,metrics=stages)
                guard()
                mark("T5")
            except StrategyNotFound as exc:
                _reject(DecisionStatus.STRATEGY_NODE_NOT_FOUND,"Strategy",str(exc))
            except (StrategyIntegrityError, sqlite3.Error, OSError) as exc:
                guard()
                _reject(DecisionStatus.STRATEGY_INVALID,"Strategy",str(exc))
            finally:
                stages["strategy_lookup_ms"]=(perf_counter_ns()-t)/1e6
            result.update(decision_status=DecisionStatus.STRATEGY_MATCHED_INCOMPLETE,
                          failure_reason="Equity and EV not executed",
                          strategy_source=selected_strategy["solver_source"],
                          strategy_version=selected_strategy["strategy_version"],
                          strategy=selected_strategy)
            if replay.get("equity_context") is None:
                result.update(range_status="RANGE_NOT_AVAILABLE",
                              failure_reason="No reviewed opponent ranges; Equity and EV not executed")
            else:
                ranges={}
                ev_context=replay.get("ev_context")
                try:
                    mark("range_started")
                    range_audit,equity_result=evaluate_equity(
                        bound,selected_strategy,check=guard,metrics=stages,deadline=deadline_ns/1e9,
                        range_output=ranges if ev_context is not None else None, timing=timing)
                except RangeUnavailable as exc:
                    guard()
                    result.update(range_status="RANGE_NOT_AVAILABLE",failure_reason=str(exc))
                except TimeoutError as exc:
                    _reject(DecisionStatus.CALCULATION_TIMEOUT,"Equity",str(exc))
                except EquityCancelled as exc:
                    _reject(DecisionStatus.CALCULATION_CANCELLED,"Equity",str(exc))
                except ValueError as exc:
                    guard()
                    result.update(decision_status=DecisionStatus.EQUITY_NOT_READY,
                                  equity_status="INCOMPLETE",failure_reason=str(exc))
                else:
                    guard()
                    mark("T7")
                    result.update(decision_status=DecisionStatus.EQUITY_COMPLETE_INCOMPLETE,
                                  range_status="COMPLETE",equity_status="COMPLETE",
                                  opponent_ranges=range_audit,equity=equity_result,
                                  failure_reason="Showdown Equity complete; EV not executed",
                                  ev_coverage_status="EV_INCOMPLETE")
                    if ev_context is not None:
                        try:
                            mark("ev_started")
                            ev=evaluate_ev(bound,result["legal_actions"],selected_strategy,
                                           ranges,range_audit,ev_context,check=guard,metrics=stages)
                        except Rejected:
                            raise
                        except (EVIncomplete,ValueError,KeyError,TypeError,AttributeError) as exc:
                            guard()
                            result.update(ev_status="EV_INCOMPLETE",
                                          failure_reason=f"EV incomplete: {exc}")
                        else:
                            guard()
                            mark("T8")
                            result.update(decision_status=DecisionStatus.EV_COMPARISON_COMPLETE,
                                          ev_status="COMPLETE",ev_coverage_status="COMPLETE_REVIEWED_SIZES",
                                          ev=ev,failure_reason="Conditional EV comparison complete")
                            guard_config = replay.get("range_policy_guard")
                            history_used = any(
                                row.get("conditioning", {}).get("opportunities") or
                                row.get("conditioning", {}).get("show_samples") for row in range_audit.values())
                            if guard_config is not None and history_used:
                                decision, baseline, mix = guard_ranges(
                                    bound, selected_strategy, result["legal_actions"], ev, range_audit, ev_context,
                                    guard_config, check=guard, metrics=stages, adjusted_ranges=ranges)
                                result["range_policy_guard"] = decision
                                result["historically_adjusted_ev"] = ev
                                decision_status = decision["status"]
                                if decision_status != "APPROVED" and baseline is not None:
                                    result["ev"] = baseline
                                proposal = decision.get("proposal")
                                chosen = ev["actions"].get(proposal, {})
                                approved = decision_status == "APPROVED"
                                final = {proposal: 1.0} if approved else mix
                                result["fusion_status"] = ("ADJUSTED" if approved else decision_status)
                                result["strategy_fusion"] = dict(
                                    status=result["fusion_status"], reason=decision["reason"],
                                    final_frequencies=final, confidence=decision.get("confidence", 0) if approved else 0,
                                    ev_guard={"approved": approved},
                                    recommended_action=chosen.get("action_type") if approved else None,
                                    recommended_amount=chosen.get("target_amount") if approved else None)
                                result["confidence"] = result["strategy_fusion"]["confidence"]
                            elif guard_config is not None:
                                result["range_policy_guard"] = dict(
                                    status="BASELINE_UNADJUSTED", reason="No qualified historical adjustment",
                                    baseline_source=selected_strategy["solver_source"])
                            else:
                                try:
                                    mark("fusion_started")
                                    fusion=evaluate_fusion(
                                        bound,selected_strategy,ev,range_audit,replay.get("exploit_context"),
                                        read_prior=lambda scope,now:self._exploit_history(scope,now,guard),
                                        check=guard,metrics=stages)
                                except Rejected:
                                    raise
                                except (FusionUnavailable,ValueError,TypeError,KeyError,AttributeError,OSError) as exc:
                                    result.update(fusion_status="NO_RELIABLE_RECOMMENDATION",
                                                  fusion_reason=str(exc))
                                else:
                                    guard()
                                    mark("T9")
                                    fusion["equity_source_interval"]=equity_result.get("confidence_interval")
                                    result.update(fusion_status=fusion["status"],strategy_fusion=fusion,


                                                  confidence=fusion["confidence"])

        except Rejected as exc:
            result.update(decision_status=exc.status,failure_reason=str(exc),error=dict(source=exc.source))
        except (ValueError,TypeError,AttributeError,KeyError) as exc:
            result.update(decision_status=DecisionStatus.STATE_INVALID,failure_reason=str(exc),error=dict(source="TableState"))
        publishable=(DecisionStatus.STRATEGY_MATCHED_INCOMPLETE,
                     DecisionStatus.EQUITY_COMPLETE_INCOMPLETE,DecisionStatus.EQUITY_NOT_READY,
                     DecisionStatus.EV_COMPARISON_COMPLETE)

        def discard_values():
            if result.pop("strategy_fusion",None) is not None:
                result.update(fusion_status="DISCARDED",selected_action=None,selected_amount=None,confidence=None)
            if result.pop("strategy",None) is not None:
                result.update(strategy_source="UNKNOWN",strategy_version="UNKNOWN")
            if result.pop("equity",None) is not None:
                result.pop("opponent_ranges",None)
                result.update(equity_status="DISCARDED",range_status="DISCARDED")
            if result.pop("ev",None) is not None:
                result.update(ev_status="DISCARDED",ev_coverage_status="EV_INCOMPLETE")

        mark("journal_lock_requested")
        with self._lock:
            mark("journal_lock_acquired")
            if result["decision_status"] in publishable:
                try:
                    guard()
                except Rejected as exc:
                    result.update(decision_status=exc.status,failure_reason=str(exc),error=dict(source=exc.source))
            if task and task.task_id in self._finished:
                result.update(decision_status=DecisionStatus.STALE_RESULT,failure_reason="Duplicate task result",error=dict(source="Task"))
            if result["decision_status"] not in publishable:
                discard_values()
            def build_final():
                return finalize(result,state,bound,LegalActionEngine().validate,(perf_counter_ns()-began)/1e6)

            mark("finalize_started")
            final=build_final()
            if result["decision_status"] in publishable:
                try:
                    guard()
                except Rejected as exc:
                    result.update(decision_status=exc.status,failure_reason=str(exc),error=dict(source=exc.source))
                    discard_values()
                    final=build_final()
            if replay.get("range_policy_guard") is not None and "range_policy_guard" not in result:
                result["range_policy_guard"] = dict(status="UNDECIDED",
                                                     reason=result.get("failure_reason") or "No reviewed EV baseline",
                                                     scenarios=[])
            if "range_conditioning" in replay:
                conditioned = {seat: values["conditioning"] for seat, values in
                               (result.get("opponent_ranges") or {}).items() if "conditioning" in values}
                diagnostics = {}
                for seat, item in replay.get("history_evidence", {}).items():
                    match = conditioned.get(seat)
                    status = item["status"]
                    if status == "PASSED_TO_ENGINE":
                        if not replay["range_conditioning"].get("profile"):
                            status = "PROFILE_DISABLED_FOR_COMPARISON"
                        elif match is None:
                            status = "TRANSMITTED_NOT_USED"
                        elif match["opportunities"] or match["show_samples"]:
                            status = "USED"
                        else:
                            status = "TRANSMITTED_INSUFFICIENT_OR_NOT_COMPARABLE"
                    diagnostics[seat] = dict(player_id=item.get("player_id"), status=status,
                                             opportunities=(match or {}).get("opportunities", {}),
                                             show_samples=(match or {}).get("show_samples", {}),
                                             adopted_reveal_hand_ids=(match or {}).get("adopted_reveal_hand_ids", {}),
                                             route=(match or {}).get("route", []))
                shown = []
                for seat, item in diagnostics.items():
                    if item["player_id"] is None:
                        continue
                    player = replay["history_evidence"][seat].get("canonical_name") or item["player_id"]
                    counts = [f"{metric} {hits}/{total}" for metric, (hits, total) in item["opportunities"].items()]
                    counts += [f"{metric} {count}" for metric, count in item["show_samples"].items()]
                    shown.append(f"{seat} {player}: " + (", ".join(counts) if counts else item["status"]))
                from .model_scope210 import describe
                result["conditioning"] = dict(
                    model_scope210=describe(diagnostics, {str(seat) for seat in conditioned}),
                    seats=diagnostics, route_steps_received=len(replay.get("panel_route", ())),
                    range_consumed=bool(conditioned), ev_consumed=result.get("ev_status") == "COMPLETE",
                    action_status="USED" if any(item["route"] for item in conditioned.values()) else "NOT_USED",
                    stop_reason=result.get("failure_reason"),
                    summary=("history " + "; ".join(shown) + f" | route steps used "
                             f"{sum(len(row['route']) for row in conditioned.values())}") if shown else "")
            mark("T10")
            stages["decision_selector_ms"]=final["computation_time"]["selector_ms"]
            result.update(final_decision=final,selected_action=final["recommended_action"],
                          selected_amount=(final["recommended_amount"] or {}).get("target_amount"),
                          total_latency_ms=(perf_counter_ns()-began)/1e6,stages=stages)
            if "panel_ids216" in replay:
                from ..decision223 import diagnose
                result["diagnostics223"] = diagnose(replay, result)
            mark("jsonl_started")
            write_start=perf_counter_ns()
            try:
                with self.log_path.open("a",encoding="utf-8") as f:
                    f.write(json.dumps(result,ensure_ascii=True,allow_nan=False)+"\n")
                ledger=(result.get("strategy_fusion") or {}).get("ev_guard")
                if ledger is not None:
                    row=dict(ledger,decision_id=result["decision_id"],task_id=result["task_id"],
                             hand_id=state.hand_id,state_version=state.revision)
                    with self.exploit_log.open("a",encoding="utf-8") as f:
                        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                stages["decision_logs_write_ms"]=(perf_counter_ns()-write_start)/1e6
            except (OSError,TypeError,ValueError) as exc:
                discard_values()
                result.update(decision_status=DecisionStatus.LOG_WRITE_FAILED,failure_reason=str(exc),error=dict(source="JSONL"))
                result.update(final_decision=build_final(),selected_action=None,selected_amount=None)
            mark("jsonl_done")
            if task:
                self._finished.add(task.task_id)
        return result



