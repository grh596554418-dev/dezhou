"""Read-only conditional advice for explicitly selected emulator training."""
from concurrent.futures import CancelledError
from ..advice184 import Latest, checkpoint, run248
from time import monotonic, perf_counter_ns
from contextlib import closing
import json
import marshal
from copy import deepcopy
from .unified69 import empty, formal, estimate, ranked
from . import profile77, squid_ui79, theory81, impact148, scenario211
from .jobs221 import Jobs
import sqlite3
from types import SimpleNamespace

from ..g54_offline_tree import evaluate
from . import conservative231, fields241

WAITING = "模拟下注建议：等待本方行动"
MISSING = "模拟下注建议：等待完整账本"


def _invalid_menu221(result):
    # Legacy fixtures omit the generated menu. An explicit rejection always
    # disowns the job before either an exact result or a fallback can appear.
    menu=result.get("legal_actions")
    return menu is not None and (not isinstance(menu,(tuple,list)) or not menu or any(
        not isinstance(row,dict) or row.get("legality_status","VERIFIED")!="VERIFIED"
        or row.get("rejection_reason") for row in menu))


def _seal222(raw, snapshot, view, decision):
    """Compare typed in-memory values only. Never load external bytes."""
    try:
        # v2 does not encode reference counts, which change when the panel
        # retains a result. Float values still retain their binary precision.
        return marshal.dumps((raw,snapshot,view,decision),2)
    except (ValueError,TypeError,OverflowError,RecursionError):
        return None


class TrainingAdvice:
    def __init__(self, *, clock=monotonic, evaluate_tree=evaluate):
        self.clock = clock
        self.evaluate_tree = evaluate_tree
        self.worker = Latest()
        self.jobs221 = Jobs()
        self.frame221 = None
        self._verified222 = None
        self.reused222 = 0
        self.resumed247 = 0
        self._shown247 = self._hidden247 = self._proof247 = None
        self.job = None
        self.job_key = None
        self.deadline = 0
        self.snapshot_key = self.snapshot_bytes = self.rendered = self.logged = None
        self.key = None
        self.picked_ns = None
        self.decision = empty("waiting", WAITING)

    @property
    def pending(self):
        return self.decision["status"] == "pending"

    @property
    def profile_text(self):
        if not isinstance(self.rendered, tuple):
            return profile77.WAITING
        theory=(self.decision.get("theory81") or {}).get("detail","")
        if self.decision["source"]=="formal" or self.decision["status"]=="verification_failed":
            return theory
        if self.decision["status"]=="hint":
            return self.decision["text"]+"\n"+self.decision["detail"]
        if self.decision["status"]=="missing_total":
            return theory or squid_ui79.MISSING
        if self.decision["status"]!="ready":
            return self.decision["text"]
        presentation = self.rendered[0].get("profile77")
        squid = self.rendered[0].get("squid_view79")
        parts = [theory] if theory else []
        note = fields241.explanation(self.rendered[1])
        if note and self.decision["source"]!="conservative":
            parts.append(note)
        if self.decision.get("ev95"):
            parts.append(self.decision["ev95"]["detail"])
        if self.decision.get("scenario_detail211"):
            parts.append(self.decision["scenario_detail211"])
        if squid:
            parts.append(squid["detail"])
        if presentation:
            parts.append("画像依据\n"+presentation["detail"])
        return "\n\n".join(parts) or profile77.WAITING

    def show(self, decision):
        self.decision = decision
        return decision["text"]

    def clear(self, reason="cleared"):
        if reason in ("occluded247","画面变化，正在重新核对"):
            self._hidden247 = self._shown247 or self._hidden247
        else:
            self._hidden247 = None
        self._shown247 = self._proof247 = None
        self._bound232 = None
        # Disown a running calculation so a later turn cannot display it.
        self._discard(reason)
        self.key = self.job_key = self.logged = self.rendered = self.picked_ns = None
        self.decision = empty("waiting",WAITING)

    def remember247(self, result, observation=None):
        """Remember a displayed, sealed simulation only. Never preserve a pending job."""
        self._shown247 = None
        if (not self.rendered or not self.job or not self.job.done() or not self._verified222
                or self._proof247 or not self.key or self.key!=self.job_key
                or self.decision.get("status")!="ready" or self.clock()>=self.deadline):
            return
        state = result["input_snapshot"]["state"]
        replay = result["input_snapshot"]["replay"]
        stamp = (observation.capture_ns if observation else
                 (replay.get("dynamic164") or {}).get("capture_ns"))
        frame = state.get("evidence")
        if (not frame or type(stamp) is not int or stamp<0
                or observation and observation.frame_id!=frame):
            return
        self._shown247 = (self.clock(),frame,stamp,self.key,self.job,self.job_snapshot,
                          self._verified222,self.picked_ns)

    def _restore247(self,key,state,replay):
        saved,self._hidden247 = self._hidden247,None
        proof = replay.get("resume247")
        if not saved or not isinstance(proof,dict):
            return False
        when,frame,stamp,prior,job,snapshot,verified,picked = saved
        now = self.clock()
        if (not _same247(prior,key) or frame!=proof.get("source_frame") or stamp!=proof.get("source_ns")
                or proof.get("frame")!=state.get("evidence") or frame==state.get("evidence")
                or type(proof.get("capture_ns")) is not int
                or not 0<proof["capture_ns"]-stamp<3_000_000_000 or not 0<=now-when<3
                or verified[0]!=_seal222(job.result(),snapshot,verified[1],verified[2])):
            return False
        # Adopt only the completed value. No new worker and no renewal of its budget.
        self.job,self.job_snapshot,self.job_replay = job,snapshot,snapshot["replay"]
        self.key = self.job_key = key
        self._verified222,self.picked_ns = verified,picked
        self.deadline = when+3
        self._proof247 = dict(proof)
        self.resumed247 += 1
        return True

    def _discard(self, reason):
        self._verified222 = None
        if self.job is not None:
            self.jobs221.finish(self.job,self.jobs221.number,self.job_replay.get("frame"))
            if not self.job.done():
                self.jobs221.log("cancelled",reason,self.frame221)
            elif self.picked_ns is None and reason!="deadline":
                self.jobs221.log("expired",reason,self.frame221)
        self.worker.discard()
        self.job = self.job_key = self.job_replay = self.job_snapshot = None

    def _expired(self, reason="deadline"):
        if self.job is not None:
            self.jobs221.log("expired",reason,self.frame221)
        self._discard(reason)
        self.rendered = None
        return self.show(empty("expired","模拟下注建议：已过期"))

    def close(self):
        self.clear("shutdown")
        self.worker.shutdown(wait=False, cancel_futures=True)

    def calculate(self, result, history_db, image, metadata, *, conditional_since=None):
        options = {"samples":400}
        engine=self.evaluate_tree
        if engine is evaluate:
            from ..base73 import run
            engine=run
            if conditional_since is not None:
                def engine(record, **kwargs):
                    return scenario211.observe(record, run, kwargs, conditional_since)
        if image is None:
            return engine(result,**options)
        with closing(sqlite3.connect(":memory:")) as connection:
            connection.deserialize(image)
            connection.row_factory = sqlite3.Row
            snapshot = SimpleNamespace(db=connection,cutoff=metadata["cutoff"],metadata=lambda:metadata)
            return engine(result,history_db=history_db,profile_snapshot=snapshot,**options)

    def timed_calculate(self, result, history_db, image, metadata, queued):
        started=monotonic()
        if self.evaluate_tree is evaluate and scenario211.request(result):
            data=self.calculate(result,history_db,image,metadata,conditional_since=queued)
        else:
            data=self.calculate(result,history_db,image,metadata)
        checkpoint()
        audit=theory81.check(data,require_baseline=self.evaluate_tree is evaluate,
                             snapshot=result.get("input_snapshot") if self.evaluate_tree is evaluate else None)
        if not isinstance(data,dict):
            data=dict(baseline=None)
        if isinstance(data.get("baseline"),dict):
            data=dict(data,baseline=dict(data["baseline"],verify81=audit))
        if not theory81.rejected(audit):
            checkpoint()
            data=self.presentation(data,result)
            if self.evaluate_tree is evaluate:
                review = scenario211.reviewed(data, result, audit)
                if review:
                    data=dict(data,review211=review,digest211=scenario211.digest([review,data["actions"]]))
        finished=monotonic()
        return {**data,"worker_timing_ms":{"queue":(started-queued)*1000,
                                            "compute":(finished-started)*1000},
                "worker_completed_monotonic":finished,"worker_completed_ns":perf_counter_ns()}

    @staticmethod
    def presentation(data,result):
        # Only touch candidate ordering after the worker's independent check.
        presentation = profile77.build(data)
        if presentation:
            usage=impact148.usage(data,profile77._selected(data))
            presentation=dict(presentation,detail=presentation["detail"]+"\n"+impact148.detail(usage))
            data = dict(data, profile77=presentation,impact148=usage)
        if data.get("actions") and data.get("baseline") and all(r.get("total_ev") is not None for r in data["actions"]):
            squid = squid_ui79.build(data,ranked(data)[1][0],result["input_snapshot"])
            if squid:
                data = dict(data,squid_view79=squid)
        return data

    def log_rendered(self, path, frame, text=None, *, latency80=None):
        if self.rendered is None or self.logged == self.key:
            return
        data, replay = self.rendered
        if self.decision["source"] in ("formal","conservative"):
            metric,rows=self.decision["source"],self.decision["actions"]
        elif self.decision["status"] in ("missing_total","hint") and data.get("baseline"):
            metric,rows=None,[]
        elif self.decision["status"] in ("invalid_total","verification_failed","no_actions"):
            metric,rows=None,[]
            # A broken payload can contain NaN or even malformed candidate objects.
            # Keep the reason, omit every route to an unverified recommendation.
            data=dict(profile_snapshot=None,history_responses={},ranges={},history_fallback=None,
                      baseline=dict(verify81=self.decision.get("verify81")),worker_timing_ms=data.get("worker_timing_ms"),
                      worker_completed_monotonic=data.get("worker_completed_monotonic"))
        else:
            metric, rows = ranked(data)
        entry = dict(decision=self.decision,baseline=data.get("baseline"), future72=data.get("future72"), samples=data.get("samples"), sampling=data.get("paired71"),
                     enumeration=data.get("enumeration"), frame=frame, decision_frame=replay["frame"], hand=replay["hand_id"],
                     source_sha256=replay["source_sha256"], metric=metric, actions=rows,
                     profile_snapshot=data["profile_snapshot"], history_responses=data["history_responses"],
                     ranges=data["ranges"], fallback=data["history_fallback"],
                     response_model=data.get("response_model"),response_regimes=data.get("response_regimes",{}),
                     deep_all_in_fallback=data.get("deep_all_in_fallback"),
                     text=text,worker_timing_ms=data.get("worker_timing_ms"),
                     rendered_monotonic=monotonic(),
                     worker_completed_monotonic=data.get("worker_completed_monotonic"))
        if "panel_ids216" in replay:
            entry["field_policy241"] = fields241.audit(replay)
        if self.decision.get("theory81"):
            entry["theory81"]=self.decision["theory81"]
        if self.decision.get("ev95"):
            entry["ev95"]={k:v for k,v in self.decision["ev95"].items() if k!="detail"}
        if latency80 is not None:
            entry["latency80"] = latency80
        if data.get("profile77"):
            # Raw evidence remains in baseline.calibration77 and history_responses.
            entry["profile77"] = {k:v for k,v in data["profile77"].items() if k!="detail"}
        if data.get("squid_view79"):
            entry["squid_view79"] = {k:v for k,v in data["squid_view79"].items() if k!="detail"}
        if "squid_counter_evidence" in replay:
            entry["squid_counter_evidence"] = replay["squid_counter_evidence"]
        for field in ("squid_evidence86", "round_evidence86", "squid_proof101", "dynamic164", "round_binding165"):
            if field in replay:
                entry[field] = replay[field]
        with path.open("a",encoding="utf8") as stream:
            stream.write(json.dumps(entry,ensure_ascii=False)+"\n")
        self.logged = self.key
        if path.name=="training_advice.jsonl":
            report=impact148.record(data,replay,self.decision,frame)
            with path.with_name("profile148.jsonl").open("a",encoding="utf8") as stream:
                stream.write(json.dumps(report,ensure_ascii=False,allow_nan=False)+"\n")

    def _inputs221(self,result,history_db,profile_snapshot,formal_enabled):
        snapshot = result["input_snapshot"]
        state, replay = snapshot["state"],snapshot["replay"]
        if replay.get("history243"):
            formal_enabled = False
        choice=formal(result,formal_enabled)
        final=result.get("final_decision")
        if (formal_enabled and not choice and isinstance(final,dict) and theory81.full_record(result)
                and final.get("decision_status")=="DECISION_READY"):
            choice=theory81.failure(dict(status="rejected",reason="formal_binding",method="verified_solver",
                                         detail="无法确认当前手牌、版本、策略来源或合法动作。"))
        metadata = snap_key = None
        if history_db is not None and profile_snapshot is not None and profile_snapshot.db is not None:
            metadata = profile_snapshot.metadata()
            snap_key = (str(history_db),profile_snapshot.key,tuple(metadata["audit_revision"]),metadata["cutoff"])
        plan211 = scenario211.request(result) if self.evaluate_tree is evaluate else None
        key_state, key_replay = _key_inputs217(state, replay)
        roles = replay.get("participants215") or {}
        formal_key=choice
        if choice and choice.get("exact_bundle")=="matched":
            # formal() has just checked this capture's digest. Retain it in
            # the decision, but a fresh capture cannot renew the time budget.
            formal_key=dict(choice,evidence={k:v for k,v in choice["evidence"].items()
                                             if k!="input_snapshot_hash"})
        parts = dict(
            hand=(state["hand_id"],state.get("table_id"),replay.get("table_id")),
            street=(state.get("street"),state.get("dealer"),state.get("actor"),replay.get("hero_seat")),
            cards=(state.get("hero_cards"),state.get("visible_cards")),
            chips=tuple(key_state.get(k) for k in ("stacks","contributions","pot"))+(key_replay.get("stacks"),),
            players=(key_state.get("seats"),*(roles.get(k) for k in ("dealt","folded","all_in","contenders","actors"))),
            route=(tuple((a["street"],a["seat"],a["kind"],a.get("amount"),a.get("pot_before"))
                         for a in replay["panel_route"]),replay.get("actions")),
            rules=tuple(replay.get(k) for k in ("game","blinds","ante","small_blind","big_blind",
                         "position","rake_rate_bps","rake_cap","legal_rule_profile","squid_payment_rule",
                         "squid_rules_status","range_conditioning","range_policy_guard","binding_error")),
            menu=(result.get("legal_actions"),state.get("legal_actions")),
            profiles=(snap_key,_opponent_profiles216(replay)),
            round=(_round_key(state,replay),key_state.get("squid_remaining"),
                   key_state.get("squid_owners"),key_replay.get("observed_squid"),plan211)
                   if replay.get("game")=="classic-squid" else None,
            history243=replay.get("history243"), formal=(formal_enabled,formal_key))
        key=tuple((k,freeze(v)) for k,v in parts.items())
        return key,choice,metadata,snap_key,plan211

    def compatible221(self,result,*,history_db=None,profile_snapshot=None,formal_enabled=False):
        if self.decision.get("source")=="conservative":
            try:
                return bool(self.key and self.clock()<self.deadline and result
                            and self._bound232==_binding232(result)
                            and conservative231.decision(result)==self.decision)
            except (ValueError,TypeError,KeyError,IndexError,AttributeError):
                return False
        if (self.key is None or not result or result.get("ledger_status")!="READY"
                or _invalid_menu221(result) or self.clock()>=self.deadline):
            return False
        try:
            s,r=result["input_snapshot"]["state"],result["input_snapshot"]["replay"]
            return (s["hero_to_act"] is True and s["hand_id"]==r["hand_id"]
                    and fields241.core_issue(s,r) is None
                    and self.key==self._inputs221(result,history_db,profile_snapshot,formal_enabled)[0])
        except (ValueError,TypeError,KeyError,IndexError,AttributeError):
            return False

    def update(self, result, *, history_db=None, profile_snapshot=None, formal_enabled=False):
        requested = self.clock()
        self.rendered = None
        snapshot = (result or {}).get("input_snapshot")
        if not snapshot or result.get("ledger_status")!="READY":
            previous=self.key
            expires=getattr(self,"deadline",0)
            self.clear("ledger_unavailable")
            choice=conservative231.decision(result) if snapshot else None
            if choice:
                replay=snapshot["replay"]
                self.key=(("conservative",freeze({k:v for k,v in choice["proof231"].items()
                                                  if k not in ("source","evidence")})),)
                self.deadline=expires if previous==self.key else requested+8
                if self.clock()>=self.deadline:
                    return self._expired()
                self._bound232=_binding232(result)
                self.rendered=(dict(profile_snapshot=None,history_responses={},ranges={},history_fallback=None),replay)
                return self.show(choice)
            reason = (result or {}).get("failure_reason")
            return self.show(empty("missing",f"{MISSING} ({reason})" if reason else MISSING))
        state, replay = snapshot["state"], snapshot["replay"]
        self.frame221 = replay.get("frame")
        if state.get("hero_to_act") is not True or not state.get("hand_id"):
            self.clear("turn_ended")
            return WAITING
        if state["hand_id"]!=replay.get("hand_id"):
            self.clear("hand_mismatch")
            return self.show(empty("mismatch",MISSING))
        if _invalid_menu221(result):
            self.clear("menu_unverified")
            return self.show(empty("verification_failed","模拟下注建议：合法动作尚未核实"))
        issue = fields241.core_issue(state,replay)
        if issue:
            self.clear("core_fields_unverified")
            return self.show(empty("verification_failed","等待核实"+issue))
        key,choice,metadata,snap_key,plan211=self._inputs221(result,history_db,profile_snapshot,formal_enabled)
        change="resumed"
        if key!=self.key and not self._restore247(key,state,replay):
            change=next((name for (name,a),(_,b) in zip(self.key or (),key) if a!=b),"initial")
            self.clear(change)
            self.key = key
            self.deadline = requested+8
        if self.clock()>=self.deadline:
            return self._expired()
        if choice is not None:
            self.rendered = (dict(profile_snapshot=None,history_responses={},ranges={},
                                  history_fallback=None),replay)
            return self.show(choice)
        if self.job is None:
            if self.evaluate_tree is evaluate:
                blocked = _blocked_round(state, replay)
                if blocked and not plan211:
                    audit = dict(status="skipped",reason="blocked",method=None)
                    baseline = dict(level="blocked",squid86=blocked,preflight184=True,verify81=audit)
                    data = dict(profile_snapshot=None,history_responses={},ranges={},
                                history_fallback=None,baseline=baseline,samples=0)
                    detail = squid_ui79.missing_text(data)
                    self.rendered = data, replay
                    return self.show(dict(empty("missing_total","模拟下注建议："+detail),
                        level="blocked",baseline_status="blocked",verify81=audit,
                        exact_bundle="unmatched" if formal_enabled else "not_loaded",
                        theory81=dict(kind="blocked",label="缺少结算信息",detail=detail)))
            self.job_key = key
            if metadata and snap_key != self.snapshot_key:
                self.snapshot_bytes = profile_snapshot.db.serialize()
                self.snapshot_key = snap_key
            work = deepcopy(result)
            remaining = self.deadline-self.clock()
            if remaining<=0:
                return self._expired()
            queued = monotonic()
            self.job = self.worker.submit(run248,queued+remaining,self.timed_calculate,work,history_db,
                                          self.snapshot_bytes if metadata else None,metadata,queued)
            # Keep the original calculation input across repeated frames of the
            # same decision. A completed worker must still match it at adoption.
            self.job_snapshot = deepcopy(snapshot)
            self.job_replay = self.job_snapshot["replay"]
            number=self.jobs221.log("started",change,self.frame221)
            jobs,frame=self.jobs221,self.frame221
            self.job.add_done_callback(lambda f:jobs.finish(f,number,frame))
        else:
            self.jobs221.log("reused","finished" if self.job.done() else "running",self.frame221)
        if not self.job.done() or self.job_key!=key:
            prefix = "精确策略未匹配" if formal_enabled else "未加载精确策略包"
            return self.show(empty("pending",f"模拟下注建议：计算中 · {prefix}，等待模拟引擎复核"))
        try:
            data = self.job.result()
            self.jobs221.finish(self.job,self.jobs221.number,self.job_replay.get("frame"))
            if self.picked_ns is None:
                self.picked_ns = perf_counter_ns()
            binding=self.job_snapshot if self.evaluate_tree is evaluate else None
            raw=data
            cached=self._verified222
            if cached and cached[0]==_seal222(raw,self.job_snapshot,cached[1],cached[2]):
                self.reused222+=1
                data,decision=cached[1:]
            else:
                self._verified222=None
                required=self.evaluate_tree is evaluate or "baseline" in data
                decision=estimate(data,_after_check222,require_verified=required,snapshot=binding)
                if decision.get("ev95"):
                    data=dict(data,baseline=dict(data["baseline"], verify81=decision["verify81"]))
                    data.pop("squid_view79",None)
                    if decision["ev95"]["game"]=="classic-squid":
                        leader=data["actions"][decision["ev95"]["leader_policy"]]
                        data["squid_view79"]=squid_ui79.build(data,leader,self.job_snapshot)
                if decision["status"] in ("ready","missing_total"):
                    seal=_seal222(raw,self.job_snapshot,data,decision)
                    if seal is not None:
                        self._verified222=seal,data,decision
            # The scenario certificate binds to the current capture. Never
            # cache its approval or reuse an earlier frame's legal menu.
            decision=dict(decision)
            if self._proof247:
                decision["resume247"] = self._proof247
            if binding and (raw.get("conditional211") or raw.get("review211")):
                decision=scenario211.show(raw,decision,binding,result)
            if self.clock() >= self.deadline:
                return self._expired()
            self.rendered = data, self.job_replay
            if decision["status"]=="verification_failed":
                decision["baseline_status"]="rejected"
            elif decision["status"] in ("missing_total","hint"):
                decision["baseline_status"]="blocked"
            else:
                decision["baseline_status"] = (data.get("baseline") or {}).get("method","unmatched" if formal_enabled else "not_loaded")
            decision["exact_bundle"] = "unmatched" if formal_enabled else "not_loaded"
            if decision["status"] in ("ready","hint"):
                self.jobs221.log("adopted",decision["status"],self.frame221)
            return self.show(conservative231.annotate(decision,replay))
        except CancelledError:
            return self._expired("worker_cancelled")
        except (ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error, ArithmeticError, TimeoutError) as error:
            return self.show(empty("error",f"模拟下注建议：计算或核验失败（{error}）"))


def _same247(previous,current):
    """The same verified owner can be explicit, locked or masked after a fold."""
    if previous==current:
        return True
    def canonical(key):
        parts = dict(key)
        facts = parts["round"]
        if not facts or facts[0][0]!="dynamic165" or not facts[0][2]:
            return key
        audit = dict(facts[0][1])
        if audit.get("status")!="verified" or not audit.get("ledger"):
            return key
        owners = tuple("present" if i in audit["holders"] else "absent" for i in range(1,10))
        if (set(audit["dealt"])!=set(range(1,10)) or facts[1]!=audit["remaining"]
                or not facts[2] or len(facts[2])!=9
                or any(v not in (None,expected) for v,expected in zip(facts[2],owners))
                or facts[3]!=freeze(dict(ownership=facts[2],remaining=facts[1]))):
            return key
        parts["round"] = (facts[0],facts[1],owners,facts[4])
        return tuple(parts.items())
    return canonical(previous)==canonical(current)


def _key_inputs217(state, replay):
    """Ignore post-fold display noise only. Preserve commitments, actions and round facts."""
    locks = (replay.get("dynamic164") or {}).get("locks218")
    if locks and state.get("squid_owners"):
        # _round_key independently revalidates the packet on every update.
        # Only equivalent round facts share a job across direct/locked reads.
        values = dict(locks.get("owners", {}))
        owners = tuple(values.get(str(i),v) for i,v in enumerate(state["squid_owners"],1))
        left = locks.get("remaining") or state.get("squid_remaining")
        state = dict(state,squid_owners=owners,squid_remaining=left)
        replay = dict(replay,observed_squid=dict(remaining=left,ownership=owners))
    folded = fields241.folded(replay)
    if not folded:
        return state,replay
    view, proof = dict(state),dict(replay)
    def mask(values):
        return tuple(None if i in folded else value for i,value in enumerate(values,1))
    for field in ("seats","stacks"):
        if view.get(field):
            view[field] = mask(view[field])
    if proof.get("stacks"):
        proof["stacks"]={s:v for s,v in proof["stacks"].items() if int(s) not in folded}
    if (proof.get("dynamic164") or {}).get("folded217") and view.get("squid_owners"):
        view["squid_owners"]=mask(view["squid_owners"])
        proof["observed_squid"]=dict(proof["observed_squid"],ownership=view["squid_owners"])
    return view,proof


def _opponent_profiles216(replay):
    """Keep only opponent models that can still participate in this decision.

    The pinned database revision/cutoff is a separate key component. Two IDs
    with similar summary stats can still yield distinct position/price samples.
    Legacy records without seat roles retain the original identity key.
    """
    players = replay.get("reviewed_player_ids", {})
    opponents = fields241.opponents(replay)
    evidence = replay.get("history_evidence", {})
    return tuple((s, players[str(s)], {k:v for k,v in (evidence.get(str(s)) or {}).items()
                 if k not in {"name","nickname","canonical_name","display_name","timestamp","revision"}})
                 for s in sorted(opponents) if str(s) in players)


def _blocked_round(state, replay):
    """Reject known failures early. Never grant eligibility from a preflight."""
    if replay.get("game") != "classic-squid":
        return None
    evidence = replay.get("squid_evidence86") or {}
    dynamic = "dynamic164" in replay or "round_binding165" in replay
    if not dynamic and ("round_evidence86" in replay or "squid_proof101" in replay
            or not isinstance(evidence,dict) or evidence.get("reason") not in
            ("nine_seats_unconfirmed","holder_conflict","counter_badge_conflict","settlement")):
        return None
    from ..participation86 import resolve
    dealt = (replay.get("legal_rule_profile") or {}).get("clockwise_dealt_seats", ())
    try:
        current, audit = resolve(SimpleNamespace(**state), replay, dealt, replay["blinds"][1])
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        return None  # Defer malformed inputs to the complete solver checks.
    if current is None and audit.get("status") == "blocked":
        return audit
    return None


def _round_key(state, replay):
    """A new frame may reuse a result only while the evidence still verifies."""
    if replay.get("game") != "classic-squid":
        return None
    evidence = replay.get("squid_evidence86") or {}
    dealt = (replay.get("legal_rule_profile") or {}).get("clockwise_dealt_seats", ())
    if "dynamic164" in replay or "round_binding165" in replay:
        from ..dynamic_ev165 import resolve
        current, audit = resolve(SimpleNamespace(**state), replay, dealt, replay["blinds"][1])
        return ("dynamic165", freeze(audit), freeze(replay["dynamic164"]["seats"]) if current else None)
    confirmation = None
    reason = evidence.get("reason") if isinstance(evidence, dict) else "invalid_evidence"
    if replay.get("round_evidence86") or "squid_proof101" in replay or reason == "nine_dealt_unconfirmed":
        from ..participation86 import resolve
        _, audit = resolve(SimpleNamespace(**state), replay, dealt, replay["blinds"][1])
        # Same confirmed facts may span multiple captures during one worker
        # job. A lost or rejected certificate must immediately disown it.
        confirmation = audit["reason"], audit.get("player"), (audit.get("recovery101") or {}).get("value")
    return tuple(dealt), reason, confirmation


def _binding232(result):
    snapshot=result["input_snapshot"]
    replay=snapshot["replay"]
    return freeze((result["conservative231"],result.get("failure_reason"),snapshot["state"],
                   replay.get("frame"),replay.get("rules_status"),replay.get("dynamic164"),
                   replay.get("panel_route"),replay.get("hand_id"),replay.get("source_sha256")))


def freeze(value):
    if isinstance(value,dict):
        return tuple((k,freeze(value[k])) for k in sorted(value,key=str))
    return tuple(map(freeze,value)) if isinstance(value,(list,tuple)) else value


def display(result):
    base=result.get("baseline") or {}
    audit=theory81.check(result,require_baseline=True) if "verify81" in base else None
    return _format222(result,audit)


def _after_check222(result):
    # Only called by estimate(), which just independently recomputed verify81
    # against the submitted snapshot and rejected any invalid payload.
    return _format222(result,(result.get("baseline") or {}).get("verify81"))


def _format222(result,audit):
    base=result.get("baseline") or {}
    if theory81.rejected(audit):
        return theory81.FAILED
    verified=(audit or {}).get("status")=="verified"
    metric, rows = ranked(result)
    squid = result.get("squid_view79") or (squid_ui79.build(result,rows[0]) if rows else None)
    if (squid and not squid["valid"]) or (metric=="chip_ev" and (result.get("baseline") or {}).get("level")=="blocked"):
        return "模拟下注建议："+squid_ui79.missing_text(result)
    heading = "模拟下注建议 | 条件近似 EV（筹码估算）"
    if result.get("enumeration"):
        heading = "模拟下注建议 | 仅河牌范围枚举（条件估算）"+(" · 数值复核通过" if verified else "")
    elif result.get("paired71"):
        heading += f" · {result['samples']} 次采样"
    if base.get("method")=="restricted_maximin":
        stamp=" · 已复核" if verified else ""
        heading=f"模拟下注建议 | B 受限矩阵{stamp} · 策略占比 / 中性 EV 估算 · {result['samples']} 次采样"
    elif base.get("level")=="C":
        heading="模拟下注建议 | C 条件 EV 估算 · 未采用矩阵策略"
    stability=result.get("confidence")
    if stability:
        heading=heading.replace("模拟下注建议 |", "模拟下注建议 · "+stability["label"]+" |")
    ev=(audit or {}).get("ev95")
    if ev:
        heading += " · "+("经典鱿鱼" if ev["game"]=="classic-squid" else "普通局")
        if ev["changed"]:
            heading += " · 鱿鱼改变中性排序"
    pool_only = metric == "chip_ev"
    if pool_only:
        heading += "，鱿鱼项未知"
    if result.get("response_regimes",{}).get("deep_all_in"):
        heading += " | 深筹码全下使用条件基准"
    labels = dict(FOLD="弃牌",CHECK="过牌",CALL="跟注到",
                  BET="下注",RAISE="加到",ALL_IN="全下到")
    lines = []
    for row in rows:
        amount = "" if row["action"] in {"FOLD","CHECK"} else f" {row['target']}"
        value = f"{row[metric]:+.1f}"
        if pool_only:
            value += " (牌池)"
        if "policy_weight" in row:
            value=f"{row['policy_weight']:.1%} / {value}"
        confidence=row.get("chip_mc95" if pool_only else "mc95")
        if confidence is not None and not result.get("enumeration"):
            value += f" ±{confidence:.1f}"
        lines.append(f"{labels[row['action']]}{amount} {value}")
    body = heading+"\n"+("首选 " if squid else "")+"   ".join(lines)
    if squid:
        body += "\n"+squid["summary"]
    if result.get("enumeration"):
        return body+"\n已枚举对手合法底牌，结果取决于范围和结算假设。"+("详见策略依据。" if squid else "")
    presentation = result.get("profile77") or profile77.build(result)
    link = " · 详见策略依据" if squid else " · 详见画像依据（策略依据页）"
    history = presentation["summary"]+link if presentation else result.get("history_fallback","")
    if result.get("future72"):
        scope = "本街剩余行动已模拟" if result["street"]=="river" else "已模拟本街剩余行动和后续街下注"
        plan=result["future72"].get("check_comparison",{})
        if plan.get("selected")=="no_invest" and any(r["action"]=="CHECK" for r in rows):
            scope+="。过牌按后续不再投入估算"
        if base.get("method")=="restricted_maximin":
            if base.get("sampling_risk"):
                scope+="。模拟按策略占比分配动作，正确率未知"
                risk=base["sampling_risk"]
                switches=(stability or {}).get("switches",{})
                kinds={"action":"动作","size":"金额"}
                if risk["changed"]:
                    scope+="。大额下注抽样压力改变首选"+kinds.get(switches.get("pressure"),"")
                elif risk["full_changed"]:
                    scope+="。全量压力对照中的首选"+kinds.get(switches.get("full_pressure"),"")+"不同"
            else:
                scope+="。按抗风险策略占比排序，EV 为中性情境"
        elif not squid and any(r.get("squid_ev") for r in rows):
            scope+="。鱿鱼付款按等概率情景估算"
        return body+"\n"+history+"\n"+scope
    return (body
            +"\n"+history+"\n基准范围按已确认行动更新，后续街按过牌到摊牌估算，鱿鱼付款为等概率情景。")




