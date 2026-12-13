"""A masked read interface and an order-invariant trainable pair decoder."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
from dataclasses import dataclass
import json, hashlib, numpy as np
from scipy.optimize import minimize
P=Path(__file__).resolve().parent
ROLES='SOR'
PAIRS=('SO','SR','OR')
MASKS=tuple(ROLES)+PAIRS+('SOR',)
def data(stem):
    return [json.loads(x) for x in (P/(stem+'.jsonl')).read_text().splitlines()]
def labels(stem,rows):
    gold=data(stem+'_gold')
    assert [a['key'] for a in gold]==[a['key'] for a in rows]
    return [set(map(tuple,row['gold'])) for row in gold]
def base(r):
    return {k:r[k] for k in ('names','predicates','attrs','boxes','B')}
def canon(seq):
    return ''.join(x for x in ROLES if x in seq)
class Reader:
    def __init__(self,r,budget=2):
        self.initial=base(r)
        self._data=r
        self.log=[]
        self.budget=budget
    def read(self,action):
        assert action in tuple(ROLES) and action not in self.log and len(self.log)<self.budget
        self.log.append(action)
        return self._data[action]
def candidates(n):
    return np.where(~np.eye(n,dtype=bool))
def encode(b,observed):
    """Equal codes imply equal logits. No names, gold categories or candidate indices as features."""
    n=len(b['boxes'])
    s,o=candidates(n)
    code=(s==b['B'][0][0]).astype(int)+2*(o==b['B'][0][1])
    if 'R' in observed:
        u,v=observed['R'][0]
        code+=4*(s==u)+8*(o==v)
    if 'S' in observed:code+=16*np.asarray(observed['S'])[s]
    if 'O' in observed:code+=96*np.asarray(observed['O'])[o]
    return s,o,code
def design(b,obs,code):
    cols=[]
    for marker,score in [(code%4,b['B'][1]),((code//4)%4,obs['R'][1] if 'R' in obs else 0.)]:
        for flag in (marker%2==1,marker>=2,marker==3):
            cols.extend((flag,flag*np.sqrt(score)))
    for rank in ((code//16)%6,code//96):
        cols.extend((rank==1,rank>0,np.where(rank>0,(6-rank)/5.,0.)))
    return np.column_stack(cols).astype(float)
def decode(b,obs,beta):
    if not obs:return tuple(b['B'][0])
    s,o,code=encode(b,obs)
    # A deterministic tie-break independent of the original order of annotated boxes.
    z=design(b,obs,code)@beta
    opts=np.flatnonzero(z==z.max())
    if len(opts)==1:
        k=opts[0]
    else:
        k=min(opts,key=lambda i:(tuple(b['boxes'][s[i]]),tuple(b['boxes'][o[i]])))
    return int(s[k]),int(o[k])
def blocks(row,gold):
    """Compress candidates with the same features while retaining exact counts."""
    b=base(row)
    for mask in MASKS:
        obs={k:row[k] for k in mask}
        s,o,c=encode(b,obs)
        keep,inv,count=np.unique(c,return_inverse=True,return_counts=True)
        correct=np.zeros(len(c),bool)
        for x,y in gold:correct|=(s==x)&(o==y)
        assert int(correct.sum())==len(gold)>0
        target=np.bincount(inv[correct],minlength=len(keep))/len(gold)
        yield design(b,obs,keep),count,target
def fit_decoder(features,idx):
    parts=[p for j in idx for p in features[j]]
    x,counts,target=(np.concatenate(c,axis=0) for c in zip(*parts))
    lens=[len(p[0]) for p in parts]
    start=np.cumsum([0]+lens[:-1])
    group=np.repeat(np.arange(len(lens)),lens)
    logcount=np.log(counts)
    true=target@x
    def f(w):
        z=x@w+logcount
        high=np.maximum.reduceat(z,start)
        ez=np.exp(z-high[group])
        den=np.add.reduceat(ez,start)
        loss=(np.sum(np.log(den)+high)-true@w)/len(MASKS)+.5*(w@w)
        grad=(x.T@(ez/den[group])-true)/len(MASKS)+w
        return loss,grad
    res=minimize(f,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':250,'ftol':1e-11})
    assert res.success
    return res.x

def init_features(b):
    xy=np.asarray(b['boxes'])
    a,d=xy[b['B'][0]]
    size=lambda t: np.maximum(t[2:]-t[:2],0.)
    joint=np.maximum(np.minimum(a[2:],d[2:])-np.maximum(a[:2],d[:2]),0).prod()
    area1,area2=size(a).prod(),size(d).prod()
    return np.array([np.log(len(xy)),np.sqrt(b['B'][1]),np.log(area1+1e-5),np.log(area2+1e-5),
        joint/(area1+area2-joint+1e-6),abs((a[0]+a[2]-d[0]-d[2])*.5),
        (a[1]+a[3]-d[1]-d[3])*.5,b['attrs'][0] is not None,b['attrs'][1] is not None,
        b['names'][0]==b['names'][1],b['predicates'][0]=='on'],float)
def feedback(b,action,v):
    a,d=b['B'][0]
    if action=='R':
        (s,o),m=v
        return np.array([s==a,o==d,s==a and o==d,np.sqrt(m),s==d,o==a],float)
    ranks=np.array(v);idx=a if action=='S' else d
    hit=ranks[idx]
    other=np.delete(ranks,idx)
    return np.array([hit==1,hit>0,(6-hit)/5 if hit else 0.,np.any(other==1),
                     np.any(other>0),np.sum(ranks>0),ranks[d if action=='S' else a]>0],float)
@dataclass
class Gate:
    mean:np.ndarray
    std:np.ndarray
    prior:np.ndarray
    weights:np.ndarray
    def __call__(self,x):
        return np.clip((x-self.mean)/self.std,-4,4)@self.weights+self.prior
def fit_gate(x,y):
    mu=x.mean(0);sd=x.std(0)
    sd[sd<1e-8]=1.
    z=np.clip((x-mu)/sd,-4,4)
    offset=z.mean(0);z=z-offset
    w=np.linalg.solve(z.T@z+.2*len(x)*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
    return Gate(mu,sd,y.mean(0)-offset@w,w)
def fold_for(rows,rep):
    ids={r['id'] for r in rows}
    seq=sorted(ids,key=lambda x:hashlib.sha256(f'active-{rep}-{x}'.encode()).hexdigest())
    return np.array([seq.index(r['id'])%5 for r in rows])
def train(rows,gold,prepared,rep):
    folds=fold_for(rows,rep)
    y=np.zeros((len(rows),3))
    for f in range(5):
        tr,ev=np.flatnonzero(folds!=f),np.flatnonzero(folds==f)
        assert not {rows[i]['id'] for i in tr}&{rows[i]['id'] for i in ev}
        w=fit_decoder(prepared,tr)
        for i in ev:
            row=rows[i]
            for k,p in enumerate(PAIRS):
                y[i,k]=decode(base(row),{a:row[a] for a in p},w) in gold[i]
    x=np.vstack([init_features(base(r)) for r in rows])
    gates={'pre':fit_gate(x,y)}
    for a in ROLES:
        h=np.vstack([feedback(base(r),a,r[a]) for r in rows])
        gates[a]=fit_gate(np.column_stack((x,h)),y)
    return gates,y
def choose(values,first=''):
    choices=[i for i,pair in enumerate(PAIRS) if first in pair]
    winner=choices[int(np.argmax(values[choices]))]
    return PAIRS[winner]
def play(row,w,gates,mode,first='',fixed='',override=None):
    """All policy decisions here use only the initial view and explicitly requested values."""
    reader=Reader(row)
    b=reader.initial
    x=init_features(b)
    obs={}
    if mode=='fixed':
        route=fixed
    elif mode=='pre':
        pair=choose(gates['pre'](x),first)
        route=(first+pair.replace(first,'')) if first else pair
    else:
        assert mode=='active' and first in tuple(ROLES)
        obs[first]=reader.read(first)
        h=feedback(b,first,obs[first]) if override is None else override
        pair=choose(gates[first](np.r_[x,h]),first)
        route=first+pair.replace(first,'')
    for a in route:
        if a not in obs:obs[a]=reader.read(a)
    assert ''.join(reader.log)==route and len(route)==2
    return route,decode(b,obs,w)
