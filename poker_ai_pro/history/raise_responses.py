"""Auditable preflop response opportunities from normalized, reviewed ledgers."""
from collections import Counter
from contextlib import closing, nullcontext

from .action_profiles import positions
from .profiles import held_hand_ids
from .store import connect, exact_player
from .projection import opportunities


def bands(increase, pot, effective, bb):
    ratio = increase/pot
    return ("<=half" if ratio<=.5 else "<=pot" if ratio<=1 else ">pot",
            None if effective is None else "<=40bb" if effective<=40*bb else "<=100bb" if effective<=100*bb else ">100bb")


_POSITION_ORDER = ("UTG","UTG+1","UTG+2","LJ","HJ","CO","BTN","SB","BB")


def _layout(roster):
    if not roster or any(r["dealt"]!=1 for r in roster):
        return None
    relative = {r["ordinal"]:("BTN" if r["position"]=="D" else r["position"]) for r in roster}
    physical = all(r["seat"] is not None for r in roster)
    relative_valid = set(relative.values())<=set(_POSITION_ORDER) and len(set(relative.values()))==len(roster)
    if physical or relative_valid:
        return physical, relative


def scan(path, game, cutoff, source, audit=None, *, connection=None, recover_legacy=True,
         exclude_hero=False, closed253=None):
    flow = Counter()
    excluded = {}
    with (nullcontext(connection) if connection is not None else closing(connect(path, read_only=True))) as db:
        hero = exact_player(db, "wepoker", "Zoom11") if exclude_hero else None
        held = held_hand_ids(db)
        hands = db.execute("""SELECT h.*,s.sha256,
            COALESCE(CASE WHEN json_extract(h.raw_json,'$.ended_utc') LIKE '%Z'
                        OR json_extract(h.raw_json,'$.ended_utc') LIKE '%+00:00'
                    THEN julianday(json_extract(h.raw_json,'$.ended_utc')) END,
               (SELECT min(julianday(a.created_utc)) FROM audits a WHERE a.hand_id=h.id
                AND a.code IN ('reviewed_legacy_source','reviewed_capture_hand','verified_replay_auto_import'))) AS as_of,
            julianday(?) AS cutoff,
            EXISTS(SELECT 1 FROM duplicate_reviews d JOIN hands linked
                   ON linked.id=CASE WHEN d.first_hand=h.id THEN d.second_hand ELSE d.first_hand END
                   JOIN sources linked_source ON linked_source.id=linked.source_id
                   WHERE h.id IN (d.first_hand,d.second_hand) AND d.status<>'distinct'
                   AND linked_source.sha256=?) AS linked_source,
            (SELECT json_extract(a.details_json,'$.video_sha256') FROM audits a WHERE a.hand_id=h.id
             AND a.code='reviewed_preflop_seats_corrected'
             AND json_extract(a.details_json,'$.video_sha256') IS NOT NULL
             ORDER BY a.id DESC LIMIT 1) AS reviewed_video,
            (SELECT max(julianday(a.created_utc)) FROM audits a WHERE a.hand_id=h.id
             AND a.code='reviewed_preflop_seats_corrected') AS correction
            FROM profile_hands h JOIN sources s ON s.id=h.source_id
            WHERE (h.sb,h.bb,h.mode)=(?,?,?) ORDER BY h.id""", (cutoff,source,*game))
        for h in hands:
            flow["reviewed_deduplicated_game_hands"] += 1
            reason = ("review_hold" if h["id"] in held else "same_source" if (h["sha256"]==source or h["reviewed_video"]==source or h["linked_source"]) else
                      "time_unknown" if h["as_of"] is None or h["cutoff"] is None else
                      "at_or_after_cutoff" if h["as_of"]>=h["cutoff"] else
                      "later_seat_correction" if h["correction"] is not None and h["correction"]>=h["cutoff"] else None)
            if reason:
                excluded.setdefault(reason,[]).append(h["id"])
                continue
            flow["before_cutoff_other_source_hands"] += 1
            all_rows = list(db.execute("SELECT * FROM roster WHERE hand_id=? ORDER BY ordinal",(h["id"],)))
            roster = [r for r in all_rows if r["dealt"]!=0]
            events = list(db.execute("SELECT * FROM events WHERE hand_id=? AND street='preflop' ORDER BY seq",(h["id"],)))
            recovered = {}
            layout = _layout(roster)
            if layout is None and recover_legacy:
                from .approved66 import lookup
                projection = lookup(h, all_rows, events)
                if projection is not None:
                    roster, events, recovered["recovery66"] = projection
                    layout = _layout(roster)
            if layout is None:
                excluded.setdefault("dealt_or_seat_unknown",[]).append(h["id"])
                continue
            physical, relative = layout
            members = {r["ordinal"]:r for r in roster}
            _, problem = opportunities(members,[dict(street="preflop",player=e["roster_ordinal"],
                kind=e["kind"],raw_amount=e["amount"],provenance="imported" if e["provenance"]!="unknown" else "unknown")
                for e in events if e["kind"]!="refund"],h["sb"],h["bb"])
            if problem:
                excluded.setdefault(problem,[]).append(h["id"])
                continue
            pos = positions(roster,h["button_seat"]) if physical else relative
            sequence = (tuple(by["ordinal"] for by in sorted(roster,key=lambda row: -row["seat"]))
                        if physical else tuple(sorted(members,key=lambda actor:_POSITION_ORDER.index(pos[actor]))))
            def after_actor(actor):
                index=sequence.index(actor)+1
                return sequence[index:]+sequence[:index]
            active = set(members)
            wagers = dict.fromkeys(active,0)
            high = raises = called = 0
            limped = set()
            facing = None
            samples = []
            pending = active.copy()
            cursor = None
            for e in events:
                kind, player, delta = e["kind"],e["roster_ordinal"],e["amount"]
                if kind == "refund":
                    continue
                if (player not in active or kind not in {"blind","fold","check","call","raise"}
                        or e["provenance"] not in {"imported","inferred"}
                        or kind in {"blind","raise","call"} and (type(delta) is not int or delta<=0)):
                    break
                if kind != "blind":
                    if player != next((actor for actor in after_actor(cursor) if actor in pending),None):
                        break
                    pending.remove(player)
                cursor = player
                before = wagers[player]
                if kind=="call" and before+delta!=high or kind=="check" and before!=high:
                    break
                if raises and before < high and kind in {"fold","call","raise"}:
                    other = members[facing["raiser"]]["stack_start"]
                    own = members[player]["stack_start"]
                    eff = min(own,other)-h["sb"]-wagers[facing["raiser"]] if (
                        type(own) is int and type(other) is int) else None
                    size, depth = bands(facing["increase"], facing["pot_before"], eff,h["bb"])
                    samples.append(dict(hand_id=h["id"],seq=e["seq"],player_id=members[player]["player_id"],
                        action=kind,position=pos.get(player),active=len(active),prior_call=bool(called), prior_call_count=called, seat=members[player]["seat"],
                        faced=high-before,raise_to=high,limped=player in limped,
                        raise_number="first" if raises==1 else "reraise",size=size,depth=depth,**facing))
                    # Only a covered, positive call or fold to an actual
                    # all-in is a certified direct response. Both starting
                    # stacks must be known. Ante is separate from wagers.
                    if (exclude_hero and type(own) is int and type(other) is int
                            and other == high + h["sb"] and own >= other
                            and kind in ("fold", "call") and high > before):
                        samples[-1].update(certified171=True,
                            pot_at_call171=len(roster)*h["sb"]+sum(wagers.values()))
                if kind=="fold":
                    active.remove(player)
                elif kind=="raise":
                    if e["amount_semantics"] != "raise_to":
                        break
                    target=delta
                    if target<=high:break
                    response_order = [
                        dict(seat=members[actor]["seat"], position=pos.get(actor), faced=target-wagers[actor],
                             limped=actor in limped)
                        for actor in after_actor(cursor) if actor in active-{player}
                    ]
                    facing=dict(increase=target-high,pot_before=len(roster)*h["sb"]+sum(wagers.values()),
                                raiser=player, raise_active=len(active),raise_seq=e["seq"],response_order=response_order)
                    high,raises,called=target,raises+1,0
                    wagers[player]=target
                    pending = active-{player}
                elif kind in {"call","blind"}:
                    wagers[player]+=delta
                    if kind=="blind":high=max(high,wagers[player])
                    elif raises:called+=1
                    else:limped.add(player)
            else:
                if recovered:
                    flow["recovered_legacy_hands"] += 1
                flow["closed_valid_preflop_hands"] += 1
                if closed253 is not None:
                    # Include limped hands and walks, even when no one faced a raise.
                    closed253(h,roster,events,bool(recovered))
                flow["opportunity_hands"] += bool(samples)
                flow["opportunities"] += len(samples)
                scope = {}
                if exclude_hero:
                    scope = dict(source_archive_sha256=h["sha256"], game=tuple(game),
                                 participants94=tuple(r["player_id"] for r in roster if r["player_id"]),
                                 inferred94=any(e["kind"] != "refund" and e["provenance"] != "imported"
                                                for e in events))
                for sample in samples:
                    if exclude_hero and (sample["player_id"] is None or sample["player_id"] == hero):
                        continue
                    yield dict(sample, as_of_julian=max(h["as_of"],h["correction"] or h["as_of"]),
                               source_sha256=h["reviewed_video"] or h["sha256"],
                               source_label=h["legacy_source"],
                               **scope, **recovered)
                continue
            excluded.setdefault("wager_or_clockwise_order_unconfirmed",[]).append(h["id"])
    if audit is not None:
        audit.update(flow=dict(flow), excluded_hands=excluded, cutoff=cutoff, excluded_source=source)


def counts(rows):
    c=Counter(r["action"] for r in rows)
    return dict(fold=c["fold"],call=c["call"],reraise=c["raise"],opportunities=sum(c.values()))

GROUP_FIELDS = ("raise_number", "active", "position", "prior_call", "size", "depth")


def grouped(rows):
    groups = {}
    for row in rows:
        key = tuple(row[field] for field in GROUP_FIELDS)
        groups.setdefault(key, []).append(row)
    return [dict(zip(GROUP_FIELDS, key), **counts(group)) for key, group in groups.items()]


def reveals(path, rows):
    keys = {(row["hand_id"], row["player_id"]) for row in rows}
    with closing(connect(path, read_only=True)) as db:
        return [dict(row) for row in db.execute("""
            SELECT v.*, r.player_id FROM opponent_reveals v JOIN roster r
            ON (r.hand_id,r.ordinal)=(v.hand_id,v.roster_ordinal)
            """) if (row["hand_id"],row["player_id"]) in keys]

ACTIONS = ("fold","call","reraise")


def response_levels(rows, *, kind, active, position, prior, size, depth, player):
    """Broaden one condition at a time; never mix raise types or heads-up with multiway."""
    same_kind = [r for r in rows if r["raise_number"]==kind]
    format_rows = [r for r in same_kind if (r["active"]>2)==(active>2)]
    same_size = [r for r in format_rows if r["size"]==size]
    same_count = [r for r in same_size if r["active"]==active]
    same_prior = [r for r in same_count if r["prior_call"]==prior]
    same_seat = [r for r in same_prior if position is not None and r["position"]==position]
    exact = [r for r in same_seat if depth is not None and r["depth"]==depth]
    levels = dict(same_kind=same_kind, same_format=format_rows, same_size=same_size,
                  same_count=same_count, same_prior_call=same_prior, same_position=same_seat,
                  exact_depth=exact)

    def usable(sample):
        return len(sample)>=12 and len({row["hand_id"] for row in sample})>=5

    group_name = next((name for name in reversed(tuple(levels)[1:]) if usable(levels[name])),None)
    personal_levels = {name:[r for r in levels[name] if player is not None and r["player_id"]==player]
                       for name in tuple(levels)[2:]}
    personal_name = next((name for name in reversed(personal_levels) if len(personal_levels[name])>=12 and usable(personal_levels[name])),None)
    group = levels[group_name] if group_name else []
    personal = personal_levels[personal_name] if personal_name else []
    if personal:
        # An individual observation can contribute to just one update.
        other = [row for row in group if row["player_id"]!=player]
        if usable(other):
            group = other
        else:
            personal_name, personal = None, []
    audit = dict(levels={name:counts(sample) for name,sample in levels.items()},
                 personal_levels={name:counts(sample) for name,sample in personal_levels.items()},
                 chosen_group=group_name, chosen_personal=personal_name,
                 group=counts(group), personal=counts(personal),
                 group_rows=[[r["hand_id"],r["seq"]] for r in group],
                 personal_rows=[[r["hand_id"],r["seq"]] for r in personal],
                 group_unknown_depth=sum(r["depth"] is None for r in group))
    return group, personal, audit


def response_mix(sample, *, cap):
    if not sample:
        return (0.,0.,0.,0.)
    # Weight by independent hands, not the number of players observed per hand.
    n = len({row["hand_id"] for row in sample})
    weight = min(cap,n/(n+36))
    observed = counts(sample)
    return (weight, *(weight*observed[action]/len(sample) for action in ACTIONS))


def shrunk_response(prior, mix):
    if type(prior) is tuple and type(mix) is tuple and len(prior)==3 and len(mix)==4:
        keep=1-mix[0]
        return (keep*prior[0]+mix[1],keep*prior[1]+mix[2],keep*prior[2]+mix[3])
    weight, *contribution = mix
    return tuple((1-weight)*previous+observed for previous,observed in zip(prior,contribution))


def first_large_rows(rows):
    """A multiway first raise remains multiway if earlier responders fold."""
    return [row for row in rows if row["raise_number"]=="first" and row["size"]==">pot"
            and row.get("raise_active",0)>2]


def first_large_mix(rows, *, position, initial_active, callers):
    """Back off in position, original field size, then number of callers."""
    callers = min(callers,2)
    conditional = [r for r in rows if min(r["prior_call_count"],2)==callers]
    field = [r for r in conditional if r["raise_active"]==initial_active]
    positioned = [r for r in field if position is not None and r["position"]==position]
    levels = (("position_field_callers",positioned),("field_callers",field),
              ("callers",conditional),("all_first_large_multiway",rows))
    chosen = next(((name, sample) for name,sample in levels
                   if len(sample)>=12 and len({r["hand_id"] for r in sample})>=5),None)
    name, sample = chosen if chosen else (None,[])
    hands = len({row["hand_id"] for row in sample})
    # The weight uses independent hands and caps the update at one half.
    weight = min(.50,hands/(hands+10))
    summary = counts(sample)
    mix = (weight, *(weight*summary[action]/len(sample) if sample else 0. for action in ACTIONS))
    return mix, dict(level=name, group=summary, hands=hands, weight=weight,
                     levels={label:dict(counts(rs),hands=len({r["hand_id"] for r in rs}))
                             for label,rs in levels},
                     group_rows=[[r["hand_id"],r["seq"]] for r in sample])
