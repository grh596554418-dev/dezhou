"""Explain changes in the winning *pure* rows across a verified finite game.

Column 0 is neutral. Other physical columns change the current opponents'
continue odds, future relative acquisition speed, or both. The sampling
stress is a separate experiment. No scenario weights, strategies or EVs
are changed here. Indices always refer to the full, original action order.
"""
from math import fsum, isfinite

TIE = 1e-8


def check_pressure(data, base, rows):
    """Check both stored comparison games before attributing a change to stress."""
    from .cert59 import verify
    from .confidence76 import eligible_prices, leader, pressure

    risk = base["sampling_risk"]
    neutral = [list(row[:risk["scenario_count"]]) for row in base["payoff"]]
    plans = [tuple(pair) for pair in base["actions"]]
    reference = next((p for p in plans if p[0] == data["ev_reference"]), None)
    if reference is None or reference[0] not in ("FOLD","CHECK"):
        raise ValueError("Missing stress reference")
    if data.get("future72", {}).get("check_comparison", {}).get("selected") == "no_invest":
        index = next((i for i, p in enumerate(plans) if p[0] == "CHECK"), None)
        if index is None:
            raise ValueError("Missing alternate check")
        plans[index] = ("CHECK_FREE", plans[index][1])
    full, audit = pressure(neutral, plans, reference, data["paired71"])
    eligible = eligible_prices(plans, risk["deep_prices"])
    from . import jam173
    costs = jam173.check(base,plans,neutral,data["paired71"],eligible,audit)
    if costs is None:
        costs = [d if use else 0. for d,use in zip(audit["full_deduction"],eligible,strict=True)]
    if (any(audit[k] != risk[k] for k in ("reference", "reference_index", "plan_indices",
            "plans", "paired_se", "full_deduction", "samples", "critical", "overlap"))
            or full != risk["full_stress"] or eligible != risk["eligible"]
            or any(eligible) != risk["applied"] or risk["deduction"] != costs):
        raise ValueError("Sampling comparison does not match paired differences")
    stressed = [row + [value] for row, value in zip(neutral, full, strict=True)]
    for name, game in (("original", neutral), ("full", stressed)):
        solution = risk[name+"_solution"]
        verify(game, dict(solution, primal=solution["policy"]))
        if (leader(rows, game, solution) != risk[name+"_lead"]
                or solution["method"] != "restricted_maximin" or solution["formal"] is not False
                or not isfinite(solution["value"])
                or abs(solution["value"] - (solution["lower"]/2 + solution["upper"]/2)) > 1e-9):
            raise ValueError("Unverified stress leader")


def decompose(base, selected):
    """Factor the EV difference between a pair using its four matching cells."""
    risk = base.get("sampling_risk")
    n = risk["scenario_count"] if risk else len(base["columns"])
    labels = [tuple(c) for c in base["columns"][:n]]
    where = {key:j for j,key in enumerate(labels)}
    if (labels[0] != (1,1) or len(where) != n or
            any((o,1) not in where or (1,w) not in where for o,w in labels)):
        raise ValueError("Missing single-axis counterfactual")
    actions, matrix = base["actions"], base["payoff"]
    kinds = [a[0] for a in actions]
    columns, winners = [], []
    groups = dict(response=[], speed=[], joint=[])
    for j, (odds, speed) in enumerate(labels):
        top = max(row[j] for row in matrix)
        leads = {i for i,row in enumerate(matrix) if top - row[j] <= TIE}
        winners.append(leads)
        columns.append(dict(odds=odds, speed=speed, leads=sorted(leads)))
        if j:
            groups["response" if speed==1 else "speed" if odds==1 else "joint"].append(j)

    def change(*sets):
        if set.intersection(*sets):
            return None
        return "size" if set.intersection(*({kinds[i] for i in s} for s in sets)) else "action"

    common = sorted(set.intersection(*winners))
    switch = change(*winners)
    neutral = winners[0]
    axes = {key:change(neutral, *(winners[j] for j in js)) for key,js in groups.items()}

    def contrast(j, before, after, kind):
        odds, speed = labels[j]
        def gap(k):
            return matrix[after][k] - matrix[before][k]
        d0, d1, d2 = gap(0), gap(where[odds,1]), gap(where[1,speed])
        observed = gap(j)
        additive = fsum((d1,d2,-d0))
        interaction = fsum((observed,-d1,-d2,d0))
        # Attribute this *same pair*. A joint flip need not require interaction.
        if speed == 1:
            source = "response"
        elif odds == 1:
            source = "speed"
        elif d1 > TIE or d2 > TIE:
            source = "either" if min(d1,d2)>TIE else "response" if d1>TIE else "speed"
        else:
            source = "joint_additive" if additive > TIE else "interaction"
        return dict(column=j, before=before, after=after, switch=kind, source=source,
                    neutral_delta=d0, response=d1-d0, speed=d2-d0,
                    interaction=interaction, gap=observed)

    conflicts = []
    for j in range(1,n):
        kind = change(neutral, winners[j])
        if kind is None:
            continue
        # Use the best surviving neutral choice in this column. If a kind
        # survives, compare its sizes, never invent an action change on a tie.
        choices = ((a,b) for a in sorted(neutral) for b in sorted(winners[j])
                   if kind=="action" or kinds[a]==kinds[b])
        a,b = max(choices, key=lambda pair:(matrix[pair[0]][j], matrix[pair[1]][j]))
        conflicts.append(contrast(j, a, b, kind))
    strongest = max((k for k,r in enumerate(conflicts) if r["switch"] == switch),
                    key=lambda k:conflicts[k]["gap"],default=None)
    primary = conflicts[strongest]["source"] if strongest is not None else None
    if switch and strongest is None:
        # E.g. {A,B}, {A}, {B}. Every column shares a neutral winner yet
        # no single winner is valid everywhere. Give a witness for *each*
        # neutral row, without selecting an arbitrary untied neutral leader.
        primary = "ties"
        for a in sorted(neutral):
            gap, j, b = max((matrix[b][j] - matrix[a][j], j, b)
                            for j in range(1,n) for b in winners[j])
            conflicts.append(contrast(j, a, b, "tie_split"))

    policy = dict(lead=selected, switch=change(neutral,{selected}),
                  neutral_gap=max(row[0] for row in matrix)-matrix[selected][0])
    pressure = None
    if risk:
        before = risk["original_lead"]
        def transition(after, values):
            return dict(lead=after, switch=change({before},{after}),
                        neutral_delta=matrix[after][0]-matrix[before][0],
                        pressure_delta=values[after]-values[before] if values else None)
        pressure = dict(original=before, overlap=risk["overlap"], applied=risk["applied"],
                        actual=transition(selected,[row[-1] for row in matrix] if risk["applied"] else None),
                        full=transition(risk["full_lead"],risk["full_stress"]))
    return dict(actions=[list(a) for a in actions], scenario_count=n, columns=columns,
                common_leads=common, neutral_leads=sorted(neutral), sensitive=bool(switch),
                axes=axes, switch=switch, primary=primary, conflicts=conflicts, strongest=strongest,
                policy=policy, pressure=pressure)
