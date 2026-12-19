"""Solve a finite chips-by-scenario game. No claims beyond its supplied payoffs."""
from math import fsum,isfinite
from .cert59 import _matrix, _bounds, verify


def _unit(v):
    v=[max(0.,x) for x in v]
    total=fsum(v)
    if not isfinite(total) or total<=0:
        raise ArithmeticError('Degenerate LP solution')
    return [x/total for x in v]


def solve(matrix):
    """Maximise min_j p' A[:,j]. Rows are moves, columns are scenarios.

    Positive affine transform B lets us solve max 1'q subject to Bq<=1.
    Normalised slack prices give the mixed action, q the adversarial mix.
    Verify both against the original unscaled matrix using cert59.
    """
    a=_matrix(matrix)
    m,n=len(a),len(a[0])
    norm=max(abs(x) for row in a for x in row) or 1.
    # Initial slack basis is feasible; objective stores negated reduced costs.
    tab=[[2.+x/norm for x in row]+[float(i==j) for j in range(m)]+[1.]
         for i,row in enumerate(a)]
    tab.append([-1.]*n+[0.]*(m+1))
    basis=list(range(n,n+m))
    for pivots in range(10000):
        # Bland's rule keeps duplicate actions/columns deterministic.
        obj=tab[-1]
        entering=next((k for k,x in enumerate(obj[:-1]) if x < -1e-12),None)
        if entering is None:
            break
        options=[(max(0.,tab[i][-1])/tab[i][entering],basis[i],i)
                 for i in range(m) if tab[i][entering]>1e-12]
        if not options:
            raise ArithmeticError('No feasible pivot')
        i=min(options)[2]
        denom=tab[i][entering]
        rod=tab[i]=[x/denom for x in tab[i]]
        basis[i]=entering
        for j,row in enumerate(tab):
            if i==j or not row[entering]:
                continue
            k=row[entering]
            tab[j]=[x-k*y for x,y in zip(row,rod)]
            tab[j][entering]=0.
    else:
        raise ArithmeticError('Pivot budget exhausted')
    q=[0.]*n
    for i,k in enumerate(basis):
        if k<n:q[k]=tab[i][-1]
    p,q=_unit(tab[-1][n:-1]),_unit(q)
    try:
        bounds=_bounds(a,p,q)
        verify(a,dict(primal=p,dual=q,**bounds))
    except ValueError as exc:
        raise ArithmeticError('No validated maximin certificate') from exc
    value=bounds['lower']/2+bounds['upper']/2
    return dict(policy=p,dual=q,**bounds,value=value,method='restricted_maximin',
                formal=False,pivots=pivots)
