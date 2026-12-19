"""Maximin certificates for finite scenario matrices, in chip units."""
from math import fsum, isfinite
from numbers import Real


def _number(x):
    try:
        if isinstance(x, Real) and not isinstance(x, bool) and isfinite(x):
            return float(x)
    except OverflowError:
        pass
    raise ValueError("Expected finite numeric entry")


def _matrix(matrix):
    try:
        rows = [[_number(a) for a in row] for row in matrix]
    except TypeError as exc:
        raise ValueError("Expected a payoff matrix") from exc
    if not rows or not rows[0] or any(len(row)!=len(rows[0]) for row in rows):
        raise ValueError("Expected a nonempty rectangular matrix")
    return rows


def _bounds(rows, p, q):
    for v,n in ((p,len(rows)),(q,len(rows[0]))):
        if (not isinstance(v,(list,tuple)) or len(v)!=n
                or any(not 0<=_number(x)<=1 for x in v) or abs(fsum(v)-1)>1e-12):
            raise ValueError("Invalid probability vector")
    try:
        lower=min(fsum(x*y for x,y in zip(p,col)) for col in zip(*rows))
        upper=max(fsum(x*y for x,y in zip(row,q)) for row in rows)
    except OverflowError as exc:
        raise ValueError("Nonfinite response") from exc
    if not -1e-10<=upper-lower<=1e-6:
        raise ValueError("Uncertified best-response gap")
    return dict(lower=lower,upper=upper,gap=max(0.,upper-lower))


def verify(matrix,cert):
    """Check both pure best responses without importing the LP solver."""
    rows=_matrix(matrix)
    if not isinstance(cert,dict):
        raise ValueError("Missing certificate")
    bounds=_bounds(rows,cert.get('primal'),cert.get('dual'))
    for key,value in bounds.items():
        if abs(_number(cert.get(key))-value)>1e-10:
            raise ValueError("Certificate bound mismatch")
    if not 0<=cert['gap']<=1e-6:
        raise ValueError("Invalid reported gap")
    return True


def certify(matrix):
    rows=_matrix(matrix)
    from scipy.optimize import linprog
    def solve(a):
        n=len(a)
        # Maximize free value v subject to v <= p.T @ a[:,j].
        lp=linprog([0]*n+[-1],A_ub=[[-x for x in col]+[1] for col in zip(*a)],
                   b_ub=[0]*len(a[0]),A_eq=[[1]*n+[0]],b_eq=[1],
                   bounds=[(0,1)]*n+[(None,None)],method='highs',
                   options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not lp.success:
            raise ValueError(lp.message)
        v=[max(0.,_number(x)) for x in lp.x[:-1]]
        return [x/fsum(v) for x in v]
    p=solve(rows)
    q=solve([[-x for x in col] for col in zip(*rows)])
    cert=dict(primal=p,dual=q,**_bounds(rows,p,q))
    verify(rows,cert)
    return cert
