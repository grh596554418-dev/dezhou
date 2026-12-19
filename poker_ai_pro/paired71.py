"""Paired Monte Carlo screening for a common simulation trajectory.

Bonferroni covers the planned pairs and three looks under a normal approximation.
It cannot bound model bias, rare unobserved outcomes or UI latency.
"""
from itertools import combinations
from math import sqrt
from statistics import NormalDist

BATCH=400
LOOKS=3
TARGET=1.45


class Paired:
    def __init__(self, choices):
        self.choices=tuple(choices)
        self.stats=[[i,j,0.,0.] for i,j in combinations(range(len(choices)),2)]
        self.n=0
        self.z=NormalDist().inv_cdf(1-.05/(2*LOOKS*max(1,len(self.stats))))
        self.first=None
        self.previous=0.
        self.setup=0.

    def add(self, returns):
        """Welford update on within-draw differences, never marginal errors."""
        self.n+=1
        for row in self.stats:
            i,j,mean,m2=row
            d=returns[i]-returns[j]
            updated=mean+(d-mean)/self.n
            row[2]=updated
            row[3]=m2+(d-mean)*(d-updated)

    def inspect(self, totals, elapsed, valid=True):
        n=self.n
        if not n or n%BATCH or n>BATCH*LOOKS:
            raise ValueError("Inspect at scheduled looks only")
        pairs=[]
        overlap=None
        leader=None
        if valid:
            # Match the public mean calculation, including free-check tie order.
            leader=max(range(len(self.choices)), key=lambda i:(
                sum(x/n for x in totals[self.choices[i]][:2]),self.choices[i][0] in ("CHECK","CHECK_FREE")))
            overlap=False
            for i,j,delta,m2 in self.stats:
                se=sqrt(max(0.,m2)/(n*(n-1)))
                low,high=delta-self.z*se,delta+self.z*se
                pairs.append(dict(i=i,j=j,delta=delta,se=se,low=low,high=high))
                # No observed variance cannot certify separation of rare paths.
                if {self.choices[i][0],self.choices[j][0]}=={"CHECK","CHECK_FREE"}:
                    continue
                if leader in (i,j) and (se==0 or (low<=0 if leader==i else high>=0)):
                    overlap=True
        if n==BATCH:self.first=overlap
        # Pay for binding and reading the history snapshot only once.
        next_batch=max(elapsed-max(self.previous,self.setup), (elapsed-self.setup)*BATCH/n)
        self.previous=elapsed
        reason=("missing_total" if not valid else "separated" if not overlap else
                "sample_cap" if n==BATCH*LOOKS else
                "time_budget" if elapsed+1.12*next_batch>=TARGET else "continue")
        return dict(setup_ms=round(self.setup*1000,2),samples=n,looks=n//BATCH,leader=leader,reason=reason,
                    overlap=overlap,initial_overlap=self.first,pairs=pairs,
                    critical=self.z,method="paired_normal_bonferroni_3_looks")
