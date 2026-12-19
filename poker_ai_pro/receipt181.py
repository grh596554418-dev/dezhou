"""Unverified banner observations and conservation-checked stack receipts."""
import json

from .archive93 import _chips, _need, _replay
from .history.reviewed import verified_actions
from .history.store import digest, json_text, transaction
from .poker_math.settlement import capped_fee
from .seat_rules import blind_seats


def _read(obs, key):
    f = obs.fields.get(key)
    return f.value if f and .78 <= f.confidence <= 1 and "conflict" not in f.reason else None


def snapshot(index, obs):
    if (obs.status!="ok" or not obs.source_id or _read(obs,"hand.settlement_banner") is not True
            or any(obs.fields.get(k) and obs.fields[k].value for k in
                   ("hand.external_transfers","hand.squid_settlement_animation"))):
        return None
    stacks = []
    for i in range(1,10):
        key = f"seat.{i}.stack_candidate"
        field = obs.fields.get(key)
        if field and "conflict" in field.reason:
            return None
        stacks.append(_read(obs,key))
    nets = _read(obs,"hand.winner_nets")
    if nets is not None and (not isinstance(nets,(list,tuple)) or len(nets)!=9):
        return None
    if obs.fields.get("hand.winner_nets") and "conflict" in obs.fields["hand.winner_nets"].reason:
        return None
    return dict(frame=index,stamp=obs.capture_ns,source=obs.source_id,
                stacks=stacks,nets=list(nets) if nets else [None]*9)


def adjacent(a,b):
    return (a and b and b["frame"]==a["frame"]+1 and b["source"]==a["source"]
            and 0 < b["stamp"]-a["stamp"] < 2_000_000_000)


def watch(archive, index, obs, window):
    """A pending row may retain two future banner readings, never an inferred winner."""
    event = archive.events[-1]
    if (event.get("status")!="pending" or archive.review or window.get("external_motion160")
            or not window["terminal_frames"] or event.get("end_frame")!=window["terminal_frames"][0]):
        return
    first = snapshot(index,obs)
    if first:
        archive.tail181 = dict(id=event["id"],table=window["table"],start=window["start"],
            end=event["end_frame"],first=obs.capture_ns,prior=first)


def observe_pending(archive, index, obs, table):
    tail = archive.tail181
    prior = tail["prior"]
    now = snapshot(index,obs)
    if (table!=tail["table"] or not adjacent(prior,now)
            or now["stamp"]-tail["first"]>6_000_000_000 or index-tail["end"]>24):
        archive.tail181 = None
        return
    tail["prior"] = now
    positive = [(i,n) for i,n in enumerate(now["nets"]) if n is not None]
    if len(positive)!=1 or now["nets"]!=prior["nets"]:
        return
    pos,net = positive[0]
    if not _chips(net) or net<=0:
        return
    archive.tail181 = None
    with transaction(archive.db) as db:
        hand = db.execute("SELECT * FROM hands WHERE id=? AND review_status='pending' "
                          "AND settlement_json IS NULL",(tail["id"],)).fetchone()
        if hand is None:
            return
        raw = json.loads(hand["raw_json"])
        if (digest(raw)!=hand["content_hash"] or raw.get("sha256")!=archive.sha256 or
                tuple(raw["table"])!=table or raw["start"]!=tail["start"] or raw["end_frame"]!=tail["end"]
                or "caption181" in raw):
            return
        last = raw["observations"][-1]
        before = last["stack_candidates"][pos]
        after = now["stacks"][pos]
        changed = (after-before if _chips(before) and _chips(after)
                   and after==prior["stacks"][pos] and after>before else None)
        raw["caption181"] = dict(status="observed_only",seat=pos+1,net=net,
            frames=[prior["frame"],index],before_frame=last["frame"],before=before,
            after=[prior["stacks"][pos],after],stack_increase=changed)
        raw["evidence_frames"] = sorted(set(raw["evidence_frames"]) | {prior["frame"],index})
        db.execute("UPDATE hands SET raw_json=?,content_hash=? WHERE id=?",
                   (json_text(raw),digest(raw),tail["id"]))


def accounting(hand,rows,route,pair):
    """Only for one pot with no all-in players, tied recipients or transfers."""
    actions,refunds = verified_actions(hand)
    dealer,seat = hand["button"],hand["winner"]
    dealt = set(range(1,10)).difference(hand["undealt"])
    sb,bb = blind_seats(dealer,dealt)
    unit,big = hand["blinds"]
    _need(unit==hand["ante"] and len(rows)>=3 and not hand.get("payouts"), "opening181")
    _need(not route["unordered_frames"] and
          [(a["player"],a["street"],a["kind"],a["raw_amount"]) for a in actions] ==
          [(a["seat"],a["street"],a["kind"],a["amount"]) for a in route["actions"]], "route181")
    pots = [0]*9
    pots[sb-1],pots[bb-1] = unit,big
    first,last = rows[0],rows[-1]
    for r in rows[:2]:
        _need(r["street"]=="preflop" and not r["board"] and not any(r["action_labels"])
              and list(r["contributions"])==pots and r["pot"]==unit*len(dealt)+sum(pots)
              and r["stack_candidates"]==first["stack_candidates"], "opening181")
    for i,r in enumerate(rows):
        _need(r["frame"]==first["frame"]+i and
              (i==0 or 0 < r["capture_ns"]-rows[i-1]["capture_ns"] < 2_000_000_000)
              and not set(r["excluded"]).intersection(dealt), "clock181")
    queue = _replay(rows,route,dealt,dealer,unit,last["frame"])
    _need(len(queue.live)==1 or queue.next_seat() is None,"open181")
    _need(queue.pot==hand["pot"]+hand["refund"] and seat in queue.live, "pot181")
    _need(all(s==seat for s,_ in refunds), "refund181")
    fee = hand["pot"]-hand["payout"]
    modes = ("floor","nearest") if big==4 else ("floor",)
    _need(fee in {capped_fee(hand["pot"],big,m) for m in modes},"rake181")
    a,b = pair
    _need(adjacent(a,b) and a["stacks"]==b["stacks"], "unstable181")
    for reading in pair:
        _need(all(n is None or i==seat and type(n) is int and n==hand["net"]
                  for i,n in enumerate(reading["nets"],1)), "net181")
    closing = b["stacks"]
    opening = first["stack_candidates"]
    for s in dealt:
        _need(queue.left[s]>0 and _chips(closing[s-1]) and
              closing[s-1]==queue.left[s]+(hand["payout"]+hand["refund"] if s==seat else 0), "stack181")
    _need(sum(opening[s-1]+unit+pots[s-1]-closing[s-1] for s in dealt)==fee, "conservation181")
    return dict(seat=seat,before_frame=last["frame"],before=queue.left[seat],
                after_frame=b["frame"],after=closing[seat-1],credit=hand["payout"]+hand["refund"])


def resolve(archive, obs, index, stacks):
    window = archive.active
    current = snapshot(index,obs)
    previous = window.pop("_receipt181",None)
    if current:
        window["_receipt181"] = current
    proof = archive._proof93
    if (not adjacent(previous,current) or archive.review or not proof or proof.reason
            or proof.external180 or window.get("external_motion160") or not proof.rows
            or proof.rows[0]["frame"]!=window["start"] or current["source"]!=proof.source
            or proof.rows[-1]["frame"]+1!=window["terminal_frames"][0]
            or index!=window["terminal_frames"][0]+2 or proof.route):
        return
    from .replay_actions import observed_route
    route = proof.route or observed_route(window["observations"],window["table"][1])
    pair = [previous,current]
    candidates = []
    for hand in archive.receipt_candidates:
        if stacks[hand["winner"]-1] is None:
            continue
        # Never overwrite any contradictory pre-credit balance supplied to the original check.
        if any(row["street"]==window["street_order"][-1] and
               row["pot_display_candidate"]==hand["pot"]+hand["refund"] and
               row["stack_candidates"][hand["winner"]-1] is not None
               for row in window["observations"]):
            continue
        try:
            credit = accounting(hand,proof.rows,route,pair)
            candidates.append((hand,credit))
        except (TypeError,KeyError,IndexError,ValueError):
            continue
    if len(candidates)==1:
        hand,credit = candidates[0]
        window["balance181"] = dict(pair=pair,rows=proof.rows,clock=proof.clock)
        window["observed_winner_credit"] = credit
        window["receipt_frames"] = [previous["frame"],index]
        archive.save(window["terminal_frames"][0],None,derived=hand)
        if archive.events[-1]["result"]!="review_conflict":
            archive.external_watch = dict(hand_id=archive.events[-1]["id"],table=window["table"],
                source=obs.source_id,start_ns=obs.capture_ns,animation=None,signed=None)


def recheck(raw,hand):
    proof = raw.get("balance181")
    if proof is None:
        return
    rows, pair = proof["rows"],proof["pair"]
    clock = proof["clock"]
    _need(len(clock)==len(rows)+2 and [i for i,t in clock]==list(range(raw["start"],raw["end_frame"]+2))
          and [t for i,t in clock[:-2]]==[r["capture_ns"] for r in rows]
          and clock[-1][1]==pair[0]["stamp"] and all(0<b[1]-a[1]<2_000_000_000 for a,b in zip(clock,clock[1:])), "clock181")
    _need(not raw.get("external_motion160") and [r["frame"] for r in pair]==raw["receipt_frames"]
          and rows[0]["frame"]==raw["start"] and rows[-1]["frame"]+1==raw["end_frame"]
          and {r["frame"] for r in rows}<=set(raw["evidence_frames"]), "binding181")
    _need(accounting(hand,rows,raw["observed_route"],pair)==raw["observed_winner_credit"], "balance181")
