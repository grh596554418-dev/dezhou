"""Independent game-specific settlement audit. No use of the EV or payout evaluators."""
from math import comb, fsum
from types import SimpleNamespace

from .verify81 import _number, _same, _sequence, _require, GAP

SEATS = set(range(1, 10))
SPEEDS = (1., .5, 2.)


def _ok(test):
    _require(test, "settlement95")


def _eq(x, y, tol=1e-9):
    _ok(_same(x, y, tol))


def _vector(values, expected, tol=1e-9):
    _ok(_sequence(values, len(expected)))
    for x, y in zip(values, expected):
        _eq(x, y, tol)


def binding(snapshot):
    """Only the game facts. The caller also checks the full input fingerprint."""
    replay, state = snapshot["replay"], snapshot["state"]
    dealt = sorted(replay["legal_rule_profile"]["clockwise_dealt_seats"])
    folded = sorted({a["seat"] for a in replay["panel_route"] if a["kind"] == "fold"})
    data = dict(game=replay["game"], blinds=list(replay["blinds"]), hero=replay["hero_seat"],
                dealt=dealt, folded=folded)
    if replay["game"] == "classic-squid":
        data.update(owners=list(state.get("squid_owners") or ()), remaining=state.get("squid_remaining"))
        if "dynamic164" in replay or "round_binding165" in replay:
            from .dynamic_ev165 import facts
            data["dynamic165"] = facts(snapshot)
            # facts() verifies the captured hand, packet, both fold routes
            # and round binding. Keep the raw owners in the input snapshot.
            packet = replay["dynamic164"]
            locks = packet.get("locks218") or {}
            for key, owner in locks.get("owners", {}).items():
                data["owners"][int(key)-1] = owner
            if locks.get("remaining") is not None:
                data["remaining"] = locks["remaining"]
            for seat in packet.get("folded217", ()):
                _ok(seat in folded)
                data["owners"][seat-1] = "present" if seat in data["dynamic165"]["holders"] else "absent"
            return data
        raw = replay.get("squid_evidence86") or {}
        if raw.get("reason") == "nine_dealt_unconfirmed":
            _ok(list(raw["owners"]) == data["owners"] and raw["remaining"] == data["remaining"])
        if "squid_proof101" in replay:
            from .squid_proof101 import validate
            proof101 = validate(SimpleNamespace(**state), replay, dealt)
            _ok(proof101 is not None and "round_evidence86" not in replay)
            data.update(owners=list(proof101["owners"]), recovery101=proof101)
        proof = replay.get("round_evidence86")
        if len(dealt) == 8 and proof and proof.get("prior") and proof.get("current"):
            current = proof["current"]
            data["round86"] = dict(digest=proof["digest"], player=current["player"], seat=current["seat"],
                                  frames=[proof[k]["binding"]["frame"] for k in ("prior", "current")])
            if "panel_seat216" in replay:
                from .participation86 import _confirmed
                data["round86"]["panel216"] = _confirmed(SimpleNamespace(**state),replay,set(dealt),
                                                          data["owners"],current["seat"])
    return data


def evidence(snapshot, outcomes=None, plans=None, reference=None):
    facts = binding(snapshot)
    if outcomes is not None and reference in outcomes:
        facts["counts"] = [list(outcomes[p]) for p in plans]
        facts["reference_counts"] = list(outcomes[reference])
    return facts


def _last(n, speed):
    # Independent exponential acquisition times. Integrate the probability
    # all n-1 peers have finished before the hero using inclusion-exclusion.
    return fsum((-1)**k*comb(n-1, k)*speed/(speed+k) for k in range(n))


def _project(row, mass, active, holders, hero, payment, dynamic=None):
    _ok(_sequence(mass, 10) and all(_number(x) and 0 <= x <= 1 for x in mass))
    _eq(fsum(mass), 1.)
    _ok(all(mass[s]==0 for s in SEATS-active))
    if row["action"] == "FOLD":
        _eq(mass[hero], 0.)
    if len(active) == 2 and row["action"] == "FOLD":
        _eq(mass[0], 0.)
    award = [0. if s in holders else mass[s] for s in range(1, 10)]
    _vector(row["award"], award)
    own = award[hero-1]
    held = fsum(mass[s] for s in holders)
    none = held + mass[0]
    _vector([row["split"], row["holder_win"], row["no_award"], row["hero_award"]],
            [mass[0], held, none, own])
    if dynamic is not None:
        _ok(row["audit"] == {"dynamic165":dynamic})
        # Independent inclusion-exclusion over the unbadged contestants.
        m = dynamic["remaining"] + 1
        count = dynamic["count"]
        risk = [0. if hero in holders or dynamic["away_missing"] else
                none*_last(m,s)+(fsum(award)-own)*_last(m-1,s) for s in SPEEDS]
        transfers = [payment*(1-count*p) for p in risk]
        _vector(row["payer"], risk)
        _vector(row["transfer"], transfers)
        return transfers
    missing = 9-len(holders)
    # Before this hand's award there are m possible payers. If another
    # nonholder wins alone, exactly m-1 remain. The hero cannot pay if held.
    payer = [0. if s in holders else none/missing + (fsum(award)-award[s-1])/(missing-1)
             for s in range(1, 10)]
    net = [payment*(1-9*p) for p in payer]
    audit = row["audit"]
    _vector(audit["payer"], payer)
    _vector(audit["transfer"], net)
    _eq(audit["payer_sum"], 1.)
    _eq(audit["transfer_sum"], 0., GAP)
    _eq(audit["hero_risk"], payer[hero-1])
    _eq(audit["hero_transfer"], net[hero-1])
    _ok(_sequence(audit["sensitivity"], 3))
    risk = [0. if hero in holders else none*_last(missing, s)+(fsum(award)-own)*_last(missing-1, s)
            for s in SPEEDS]
    transfers = [payment*(1-9*p) for p in risk]
    _vector(row["payer"], risk)
    _vector(row["transfer"], transfers)
    for r, speed, p, t in zip(audit["sensitivity"], SPEEDS, risk, transfers):
        _vector([r["speed"], r["hero_risk"], r["hero_transfer"]], [speed, p, t])
    return transfers


def _recovery(facts, part):
    """Check the one missing badge independently of the inferred owner list."""
    from .base73 import digest
    from .participation86 import recovery_detail
    proof = facts["recovery101"]
    _ok(isinstance(proof, dict) and digest(proof) == digest(part["recovery101"]))
    raw = proof["raw_owners"]
    _ok(facts["dealt"] == list(range(1, 10)) and facts["hero"] == 1
        and type(proof["seat"]) is int and proof["seat"] == 1
        and proof["source"] == "one_obscured_conservation"
        and _sequence(raw, 9) and raw[0] is None
        and all(x in ("present", "absent") for x in raw[1:])
        and type(proof["counter"]) is int and proof["counter"] == facts["remaining"]
        and type(proof["frame"]) is int and proof["frame"] >= 0
        and isinstance(proof["evidence"], str) and proof["evidence"]
        and isinstance(proof["digest"], str) and len(proof["digest"]) == 64
        and all(c in "0123456789abcdef" for c in proof["digest"]))
    missing = 8 - proof["counter"] - raw[1:].count("present")
    _ok(missing in (0, 1) and proof["value"] == ("present" if missing else "absent")
        and list(facts["owners"]) == proof["owners"] == [proof["value"], *raw[1:]]
        and part["reason"] == "nine_dealt_conservation" and part["detail"] == recovery_detail(proof))


def _squid(data, facts, rows, base, active, exact, hero, bb):
    part, detail = base["squid86"], base["squid79"]
    owners, left = facts["owners"], facts["remaining"]
    dynamic = facts.get("dynamic165")
    if dynamic is not None:
        from .round162 import RULE_ID
        _ok(detail["dynamic165"] == dynamic and part["reason"] == "dynamic165"
            and part["status"] == "verified" and dynamic["rule"] == RULE_ID)
        _ok(all(part[k] == v for k,v in dynamic.items()))
        holders = set(dynamic["holders"])
        seated = set(facts["dealt"])
        count = dynamic["count"]
        _ok(holders <= seated and dynamic["dealt"] == facts["dealt"] and
            dynamic["away_missing"] in (0,1) and type(dynamic["away"]) is int and
            dynamic["away"] >= dynamic["away_missing"] and count == len(seated)+dynamic["away"]
            and type(left) is int and left > dynamic["away_missing"] and
            left == len(seated)-len(holders)+dynamic["away_missing"]-1)
        _ok(_sequence(owners,9) and all(
            (s==hero==1 and owners[s-1] is None) or
            owners[s-1] == ("present" if s in holders else "absent") for s in seated))
    else:
        _ok("dynamic165" not in detail)
        seated, count = SEATS, 9
        _legacy_round(facts,part,owners,left)
        holders = {s for s in SEATS if owners[s-1]=="present"}
    return _settlement(data,facts,rows,base,active,exact,hero,bb,seated,count,holders,dynamic)

def _legacy_round(facts,part,owners,left):
    _ok(_sequence(owners, 9) and all(x in ("present", "absent") for x in owners))
    holders = {s for s in SEATS if owners[s-1]=="present"}
    _ok(type(left) is int and 0 < left == 8-len(holders))
    missing = sorted(SEATS-set(facts["dealt"]))
    _ok(part["status"]=="verified" and len(missing)<=1)
    _vector(part["round_seats"], sorted(SEATS))
    _vector(part["dealt"], facts["dealt"])
    _vector(part["not_dealt"], missing)
    _ok(("recovery101" in facts) == ("recovery101" in part))
    if missing:
        _ok("recovery101" not in facts)
        raw = facts["round86"]
        _ok(part["reason"]=="nine_round_eight_dealt" and type(raw["seat"]) is int
            and raw["seat"]==missing[0] in holders
            and part["player"]==raw["player"] and (raw.get("panel216") is True or
                type(raw["player"]) is int and raw["player"]>0)
            and part["digest"]==raw["digest"] and len(raw["digest"])==64
            and part["evidence_frames"]==raw["frames"] and len(raw["frames"])==2
            and raw["frames"][0]<raw["frames"][1])
    elif "recovery101" in facts:
        _ok("round86" not in facts)
        _recovery(facts, part)
    else:
        _ok(part["reason"]=="nine_dealt" and "round86" not in facts)

def _settlement(data,facts,rows,base,active,exact,hero,bb,seated,count,holders,dynamic):
    part,detail = base["squid86"],base["squid79"]
    left = facts["remaining"]
    for record in (part, detail):
        _vector(record["holders"], sorted(holders))
        _eq(record["remaining"], left)
    _vector(detail["nonholders"], sorted(seated-holders))
    _ok(detail["hero_holds"] is (hero in holders) and detail["included_in_total"] is True
        and detail["samples"]==data["samples"] and detail["method"]==(
            "conditional_enumeration" if exact else "sampled_main_pot"))
    _vector(detail["speeds"], SPEEDS)
    payment = 6*bb
    _vector([detail["hero"], detail["bb"], detail["payment_per_winner"],
             detail["payer_cost"], detail["payer_swing"]], [hero, bb, payment, (count-1)*payment, count*payment])
    if exact:
        _ok(len(active)==2 and detail["enumerated_combos"]==data["enumeration"]["enumerated_combos"])
        other, = active-{hero}
        outcomes = data["enumeration"]["outcomes"]
        fold, call = [0.]*10, [0.]*10
        fold[other] = 1.
        call[0], call[hero], call[other] = (outcomes[k] for k in ("tie","win","loss"))
        masses, ref_mass = (fold, call), fold
    else:
        n = data["samples"]
        _ok(type(n) is int and n>0 and _sequence(facts["counts"], len(rows)))
        def normalized(values):
            _ok(_sequence(values, 10) and all(type(x) is int and x>=0 for x in values) and sum(values)==n)
            return [x/n for x in values]
        masses = [normalized(row) for row in facts["counts"]]
        ref_mass = normalized(facts["reference_counts"])
    ref = detail["reference"]
    _ok(ref["action"] == ref["plan"] == data["ev_reference"] and ref["action"] in ("FOLD","CHECK"))
    _vector(ref["delta"], [0.]*3)
    _vector(ref["break_even_extra"], [0.]*3)
    ref_net = _project(ref, ref_mass, active, holders, hero, payment, dynamic)
    _ok(_sequence(detail["rows"], len(rows)))
    free = data.get("future72",{}).get("check_comparison",{}).get("selected")=="no_invest"
    found = False
    for i, (row, entry, mass) in enumerate(zip(rows, detail["rows"], masses)):
        action = row["action"]
        plan = "CHECK_FREE" if action=="CHECK" and free else action
        _ok(entry["plan"]==plan and entry["action"]==action and entry["target"]==row["target"])
        if action == ref["action"]:
            found = True
            _eq(row["target"], ref["target"])
            if plan == action:
                _vector(mass, ref_mass)
        values = _project(entry, mass, active, holders, hero, payment, dynamic)
        delta = [a-b for a,b in zip(values, ref_net)]
        _vector(entry["delta"], delta)
        _vector(entry["break_even_extra"], [max(0., x) for x in delta])
        _eq(row["squid_ev"], delta[0], GAP)
        if not exact:
            for j in range(1 if hero in holders else 3):
                _eq(base["payoff"][i][j], row["chip_ev"]+delta[j], GAP)
    _ok(found)
    return hero not in holders


def _leaders(rows, robust):
    def top(metric):
        maximum = max(r[metric] for r in rows)
        return [i for i, r in enumerate(rows) if maximum-r[metric] <= 1e-8]
    chip, total = top("chip_ev"), top("total_ev")
    def rank(i):
        r = rows[i]
        score = (r["total_ev"], r["action"]=="CHECK")
        return (r["policy_weight"], r["stress_min"], *score) if robust else score
    lead = max(range(len(rows)), key=rank)
    common = [i for i in chip if i in total]
    c, t = (common or chip)[0], (common or total)[0]
    return dict(leader_policy=lead, leader_chip=c, leader_total=t, changed=not common,
                chip_gap=max(0.,rows[c]["chip_ev"]-rows[lead]["chip_ev"]),
                total_gap=max(0.,rows[t]["total_ev"]-rows[lead]["total_ev"]),
                policy_changed=lead not in total, chip_leads=chip, total_leads=total)


def review(data, base, rows, snapshot):
    facts = base.get("settlement95")
    if (facts is None and snapshot is None and "settlement95" not in base
            and "settlement_schema" not in base and base.get("panel_version", 0)<95):
        return None
    _ok(isinstance(facts, dict) and base.get("settlement_schema")==95)
    if snapshot is not None:
        from .base73 import digest
        _ok(base["input_sha256"] == digest(snapshot))
        expected = binding(snapshot)
        _ok(("dynamic165" in expected) == ("dynamic165" in facts))
        _ok(("recovery101" in expected) == ("recovery101" in facts))
        for key, value in expected.items():
            _ok(facts.get(key) == value)
    exact = base.get("method") == "conditional_enumeration"
    game = facts["game"]
    hero, dealt, folded = facts["hero"], facts["dealt"], facts["folded"]
    _ok(type(hero) is int and all(type(s) is int for s in (*dealt, *folded))
        and 2<=len(dealt)<=9 and dealt==sorted(set(dealt)) and set(dealt)<=SEATS
        and folded==sorted(set(folded)) and set(folded)<=set(dealt))
    active = set(dealt)-set(folded)
    _ok(hero in active and len(active)>=2 and tuple(facts["blinds"]) in ((2,4),(3,6)))
    _ok(all(type(n) is int for n in facts["blinds"]))
    _ok({int(s) for s in data["ranges"]} == active-{hero})
    _ok({e["seat"] for e in data["prefix"] if e["kind"]=="fold"} == set(folded))
    bb = facts["blinds"][1]
    _ok(type(bb) is int and game in ("standard","classic-squid"))
    leaders = _leaders(rows,base.get("method")=="restricted_maximin")
    multi = False
    if game=="standard":
        _ok("squid79" not in base and "squid86" not in base and not any(k in facts for k in (
            "counts", "reference_counts", "owners", "remaining", "round86", "recovery101")))
        for row in rows:
            _eq(row["squid_ev"], 0., 0.)
            _eq(row["total_ev"], row["chip_ev"], GAP)
    else:
        multi = _squid(data, facts, rows, base, active, exact, hero, bb)
        detail = base["squid79"]
        for target, source in (("chip_leads","chip_leads"), ("total_leads","total_leads"),
                               ("chip_lead","leader_chip"), ("total_lead","leader_total"),
                               ("lead_changed","changed")):
            _ok(detail[target]==leaders[source])
    if not exact:
        columns = base["columns"]
        neutral = [(o, w) for o in (1., .8, 1.25) for w in (SPEEDS if multi else (1.,))]
        if columns[-1][0]=="deep_price_stress":
            columns = columns[:-1]
        _ok([tuple(x) for x in columns]==neutral)
    return dict(status="verified",game=game,method="conditional_enumeration" if exact else "sampled_main_pot",
                **leaders)
