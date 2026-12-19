"""Same-street balance proof. Never replace a true balance by the effective cap."""


def infer(rows, seat):
    anchor = rows[-1]
    j = seat-1
    if seat in anchor["folded217"] or anchor["all_in220"]:
        return
    total = first = None
    last = anchor
    for row in reversed(rows):
        chips = row.get("contributions")
        if (row["street"]!=anchor["street"] or not chips or not row["seats230"]
                or row["seats230"][j] is False or row["exclude230"]
                or row["identity230"]!=anchor["identity230"]
                or row["epochs230"]!=anchor["epochs230"]
                or row["collected"]!=anchor["collected"] or row["all_in220"]
                or row["pot"]!=row["collected"]+sum(chips)):
            return
        if row is not anchor and (last["frame"]!=row["frame"]+1
                or not 0<last["capture_ns"]-row["capture_ns"]<last["ttl_ns"]
                or any(a>b for a,b in zip(chips,last["contributions"]))):
            return
        last=row
        direct = (row.get("direct209") or (None,)*9)[j]
        extra = row["stack_supplement"][j]
        for n in (direct,extra):
            if n is None:
                continue
            if type(n) is not int or n<=0 or total not in (None,n+chips[j]):
                return
            total=n+chips[j]
        if ((direct is not None and row["seats230"][j] is True)
                or extra is not None and anchor["frame"]-row["frame"]<=1
                and chips[j]==anchor["contributions"][j]):
            if first==row["frame"]+1:
                remaining=total-anchor["contributions"][j]
                if remaining>0:
                    return dict(amount=remaining,frames=sorted({row["frame"],first,anchor["frame"]}),
                                debit=anchor["contributions"][j]-chips[j],
                                basis="verified_balance_less_wagers230")
                return
            first=row["frame"]


def effective(state, dealt, folded):
    """Heads-up caps per opponent; actual balances remain available for side pots."""
    hero = state.stacks[0]
    if type(hero) is not int or 1 not in dealt:
        return {}
    ceiling = hero+state.contributions[0]
    return {str(i):dict(street_cap=min(ceiling,state.stacks[i-1]+state.contributions[i-1]),
                        covers=state.stacks[i-1]+state.contributions[i-1]>=ceiling)
            for i in dealt if i!=1 and i not in folded and type(state.stacks[i-1]) is int}
