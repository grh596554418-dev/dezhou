"""Known-only features and disclosed heuristic policy family."""
from study51 import np,mask_rank,Counter,validate_cards
from preflop_study import RANKS
from pathlib import Path
import json
out=Path('poker_ai_pro_reports/phase5_wide')
def savefile(name,x):
    out.mkdir(parents=True,exist_ok=True)
    (out/name).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),'utf8')
windows=[{14,2,3,4,5}]+[set(range(i,i+5)) for i in range(2,11)]
def describe(hand,board):
    if len(board) not in (3,4,5) or len(hand)!=2:raise ValueError('street')
    cards=validate_cards([*hand,*board])
    r=[RANKS.index(c[0])+2 for c in cards];h=r[:2];b=r[2:]
    suit=Counter(c[1] for c in board)
    best=mask_rank(cards);cat=best[0]
    pair='none'
    if cat==1:
        p=best[1]
        pair=('board' if p not in h else 'over' if p>max(b) else 'top' if p==max(b) else 'middle' if p>min(b) else 'low')
    draw=len(board)<5
    fd=draw and any(suit[c[1]]+sum(x[1]==c[1] for x in hand)==4 for c in hand)
    block=any(c[0]=='A' and suit[c[1]]>=2 for c in hand)
    outs=set()
    if draw and cat<4:
        for w in windows:
            if len(w-set(r))==1 and len(w-set(b))>1:outs.update(w-set(r))
    return (cat,pair,max(h)//4,fd,min(2,len(outs)),block,len(set(b))<len(b),max(suit.values())>=3,max(len(w.intersection(b)) for w in windows)>=3)
def value(f):
    c,p,k,fd,sd,block,paired,wet,connected=f
    base=[.08,.40,.73,.83,.89,.94,.98,.995,1][c]
    if c==1:base={'board':.13,'low':.30,'middle':.42,'top':.57,'over':.65}[p]
    return min(1,base+.025*k+.19*fd+.085*sd+.035*block-.04*paired-.055*wet-.025*connected)
def decision(s,bias):
    return np.where(s+bias>=.79,2,np.where(s+bias>=.54,1,0))
def features(rows,counts=None):
    train=counts is None
    ref=Counter() if train else counts
    n=len(rows[0][0]);shape=(3,len(rows),n)
    fine=np.zeros(shape);coarse=np.zeros(shape);fallback=np.zeros(shape,dtype=bool)
    for j,(hands,b) in enumerate(rows):
        for i,(_,hand) in enumerate(hands):
            for t in range(3):
                f=describe(hand,b[:3+t])
                if train:ref[t,f]+=1
                fine[t,j,i]=value(f);coarse[t,j,i]=.62 if f[0] else .16
                fallback[t,j,i]=not train and ref[t,f]<8
    # Rare states share the same deterministic feature rule. No fitted per-key action table.
    return fine,coarse,ref,fallback
def examples():
    result=[]
    for hand,board in [('AhAd','Qs7h2d'),('3h3d','Qs7h2d'),('AhKh','QhJh2c'),('AcKs','QhJh2c'),('As8s','QsJsTs'),('4c3d','As2d9c')]:
        f=describe([hand[:2],hand[2:]],[board[j:j+2] for j in range(0,len(board),2)])
        result.append(dict(hand=hand,board=board,features=f,score=value(f),action=int(decision(value(f),0)),call=value(f)>=.40))
    assert result[0]['action']!=result[1]['action'] and result[2]['call']!=result[3]['call']
    savefile('examples.json',result)
if __name__=='__main__':examples()

