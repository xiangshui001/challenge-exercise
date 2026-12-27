"""Deterministic proposal, inspection, stopping and reactivation rules."""
from dataclasses import dataclass
from typing import NamedTuple
MODES=('ignore','verify','fixed_S','fixed_O','last_diff','reverse','one_hit',
       'tie_retry','vote','search','search_S','search_O')
SOURCES=('adapted','native','roi')
def roles(n):
    return {2:'SO',3:'SMO'}[n]
def compare(i,j):
    # Missing from both lists is a tie, never a negative label.
    a=i or 6
    b=j or 6
    return int(b<a)-int(a<b)
class Evidence:
    def __init__(self,row,source):
        self.source=source
        self.store=row['ranks'][source]
        self.log=[]
        self.history=[]
    def inspect(self,k,i,j,expand=False):
        assert k not in self.log
        self.log.append(k)
        rr=self.store[k]
        a=rr[i];b=rr[j]
        self.history.append((k,a,b))
        # Only the search diagnostic can inspect other boxes, and only when both entries are absent.
        nominee=None
        if expand and not a and not b:
            hits=[x for x,t in enumerate(rr) if t==1]
            if len(hits)==1:nominee=hits[0]
        return a,b,nominee
@dataclass(frozen=True)
class Prediction:
    left:tuple
    right:tuple
    preliminary:tuple
    selected:tuple
    log:tuple
    kind:str
    expand:bool
    def letters(self):
        return ''.join(roles(len(self.left))[k] for k,a,b in self.log)
def run(row,source='adapted',mode='verify',bank=None,fused=None):
    if fused is None:
        a,b=tuple(row['B'][0]),tuple(row['R'][0])
    else:
        assert mode in ('ignore','verify','reverse','one_hit')
        a,b=map(tuple,row['fused'][fused])
    m=b if row['R'][1]>row['B'][1] else a
    bank=Evidence(row,source) if bank is None else bank
    def stop(y,status,open_col=False):
        return Prediction(a,b,m,y,tuple(bank.history),status,open_col)
    dif=[k for k in range(len(a)) if a[k]!=b[k]]
    if not dif and mode not in ('search_S','search_O'):return stop(m,'agree')
    if fused is not None:
        # Fixed third action. No additional inspection of a previously observed role.
        todo=[1 if fused=='SR' else 0]
    elif mode=='fixed_S' or not dif and mode=='search_S':todo=[0]
    elif mode=='fixed_O' or not dif and mode=='search_O':todo=[len(a)-1]
    elif mode=='last_diff':todo=dif[-1:]
    elif mode in ('vote','tie_retry'):todo=dif
    else:todo=dif[:1]
    votes=[]
    for k in todo:
        search=mode.startswith('search')
        i,j,nominee=bank.inspect(k,a[k],b[k],expand=search)
        if mode=='ignore':return stop(m,'ignored')
        if search and i==j==0:
            if nominee is not None and nominee not in m:
                y=list(m);y[k]=nominee
                return stop(tuple(y),'new_box',True)
            return stop(m,'no_unique_box',True)
        v=compare(i,j)
        if mode=='reverse':v=-v
        if mode=='one_hit' and i and j:v=0
        votes.append(v)
        if mode=='tie_retry' and v:break
    t=sum(votes)
    return stop(a if t<0 else b if t>0 else m,'B' if t<0 else 'R' if t>0 else 'tie')
