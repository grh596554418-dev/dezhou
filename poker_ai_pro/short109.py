"""Restricted heads-up BB prior for an effective ten-BB open shove."""
from .pf_ranges import hand_class


def eligible(*, game, dealt, bb, ante, position, due, call, minimum, active,
             callers, raises, total, last, all_in):
    # Street total after posting a half-blind ante. Both 3/6/3 and 2/4/2
    # have exactly 12 BB in the contestable pot before BB adds 9 BB.
    return (game=="standard" and dealt==active==2 and bb in (4,6) and 2*ante==bb
            and position=="BB" and raises==1 and not callers and last and all_in
            and minimum is None and call==10*bb and due==9*bb and total==12*bb)


def defend(hand, mass):
    """A conservative floor only for TT+ and AQ+. Leave all other hands alone."""
    if mass[2] or mass[1]>=.90:
        return mass
    name = hand_class(hand)
    if name in {"TT","JJ","QQ","KK","AA","AQs","AQo","AKs","AKo"}:
        return (.1,.9,0.)
    return mass


def apply_plan(plan,hand):
    old = plan["mass"]
    mass = defend(hand,(old["fold"],old["passive"],old["raise"]))
    return dict(plan,mass=dict(zip(("fold","passive","raise"),mass)),
                price76=dict(plan["price76"],prior_continue=1.-mass[0]),
                short109=dict(before=old["passive"],after=mass[1]))
