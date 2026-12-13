"""A budgeted search policy on frozen image/text readouts. Training never needs test labels."""
import experts as E
from experts import P, data, labels, np, hashlib
import geometry as G
from dataclasses import dataclass
from collections import Counter
from scipy.special import expit
from scipy.optimize import minimize
import csv,json
MODES=('none','S','O','both')
def save(stem,rows):
    with (P/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def table(stem):
    with (P/(stem+'.csv')).open() as f:return list(csv.DictReader(f))
def verify_hashes():
    for line in (P/'inputs.sha256').read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==h
def pair(z):return '-'.join(str(i) for i in z)
def rows(split):
    a=data(split);b=data(split+'_boxes')
    out=[]
    for x,y in zip(a,b,strict=True):
        assert x['id']==y['id']
        # Discard all other sources and previous fusion predictions before feature creation.
        out.append(dict({k:x[k] for k in ('key','id','B','R','names','attrs','predicates')},
                        boxes=y['boxes'],cols=x['ranks']['adapted']))
    return out
def displayed(q):return (tuple(q['B'][0]),tuple(q['R'][0]))
def local_ids(q):
    a,b=displayed(q)
    return [{a[i],b[i]} for i in [0,1]]
class Access:
    """Initial checks expose just proposed roles. Opening a column is a separately logged action."""
    def __init__(self,r,allow=()):
        self.q={k:v for k,v in r.items() if k!='cols'}
        self.allow=set(allow);self.actual=[]
        self._cols=r['cols']
        self._anchor=local_ids(self.q)
        self.local=[{i:self._cols[j][i] for i in sorted(indices)} for j,indices in enumerate(self._anchor)]
    def open(self,j):
        assert j in self.allow and j not in self.actual
        self.actual.append(j)
        return dict(enumerate(self._cols[j]))
def view(q,mode):
    allow={0:(),1:(0,),2:(1,),3:(0,1)}[mode]
    bank=Access(q,allow)
    ranks=list(bank.local)
    for j in allow:ranks[j]=bank.open(j)
    assert tuple(bank.actual)==allow
    return bank.q,ranks

def local_features(r,gw,check=True):
    # No scanning of the rest of the image or scoring of alternative boxes.
    if check:
        bank=Access(r);q=bank.q;rank=bank.local
    else:q={k:v for k,v in r.items() if k!='cols'}
    a,b=displayed(q)
    pos=np.array([a,b])
    geo=G.geom(q['boxes'],*pos.T)@gw
    size=np.array(q['boxes'])
    area=np.prod(np.maximum(.0001,size[:,2:]-size[:,:2]),1)
    base=[np.log(len(size)),np.sqrt(q['B'][1]),np.sqrt(q['R'][1]),a[0]!=b[0],a[1]!=b[1],
          geo[0],geo[1],q['attrs'][0]!=None,q['attrs'][1]!=None]
    def feat(j):
        x,y=a[j],b[j]
        l=[np.log(area[x]),np.log(area[y])]
        if check:
            v=[rank[j][x],rank[j][y]]
            strength=[0. if z==0 else (6-z)/5 for z in v]
            l.extend(strength+[max(strength),min(strength),int(max(strength)==0)])
        return l
    s,o=feat(0),feat(1)
    x=np.asarray(base+s+o,float)
    side=np.array([base+[j]+(o+s if j else s+o) for j in [0,1]],float)
    return x,side
@dataclass
class State:
    pool:tuple
    choice:tuple
    first_gap:float
    top:float
    extra:np.ndarray
    def covers(self,g):return any(z in g for z in self.pool)
def score(q,cols,mode,w,gw):
    # Only the ranks for visible boxes are supplied. Enumeration is restricted before scoring.
    a,b=displayed(q);initial={a,b};ix=local_ids(q)
    added=[{k for k,v in cols[j].items() if v>0 and k not in ix[j]} for j in [0,1]]
    sets=[ix[j]|added[j] for j in (0,1)]
    eligible=initial|{(x,y) for x in sets[0] for y in sets[1] if x!=y and
                     (mode==3 or x in added[0] or y in added[1])}
    pool=tuple(sorted(eligible));s,o=np.array(pool).T
    code=(s==a[0]).astype(int)+2*(o==a[1])+4*(s==b[0])+8*(o==b[1])
    code+=np.array([16*cols[0][i]+96*cols[1][j] for i,j in pool])
    weights=w.copy()
    if q['R'][1]>q['B'][1]:weights[:6]=0.
    z=E.design(q,{'R':q['R']},code)@weights+G.geom(q['boxes'],s,o)@gw
    def order(k):return (-z[k],tuple(q['boxes'][s[k]]),tuple(q['boxes'][o[k]]),k)
    idx=sorted(range(len(pool)),key=order)
    i=idx[0]
    gap=float(z[i]-z[idx[1]]) if len(pool)>1 else 0.
    v=np.zeros(7)
    if mode in (1,2):
        j=mode-1
        new=[k for k,e in enumerate(pool) if e not in initial]
        base=max(z[k] for k,e in enumerate(pool) if e in initial)
        val=[cols[j][k] for k in added[j]]
        v=np.array([np.log1p(len(added[j])),sum(t==1 for t in val),min(val,default=6),
             float(z[i]-base),float(gap),pool[i] not in initial,
             max((float(z[k]-base) for k in new),default=-5.)])
    return State(pool,pool[i],gap,float(z[i]),v)

def states(r,w,g):
    return [score(*view(r,m),m,w,g) for m in range(4)]
def stack_features(r,geom,check):
    x,y=zip(*(local_features(q,geom,check) for q in r))
    return np.stack(x),np.stack(y)
def second_features(side,stages):
    return np.concatenate([side,np.array([[u[1].extra,u[2].extra] for u in stages])],axis=2)
def gold_targets(rs,states,gold):
    cov=np.array([[u.covers(g) for u in us] for us,g in zip(states,gold)])
    correct=np.array([[u.choice in g for u in us] for us,g in zip(states,gold)])
    missing=np.array([[not any(q[j] in local_ids(r)[j] for q in g) for j in [0,1]] for r,g in zip(rs,gold)])
    return dict(risk=~cov[:,0],miss=missing,
       rescue=(~cov[:,0,None])&cov[:,1:3],gain=correct[:,1:3].astype(float)-correct[:,0,None],
       deep=(~cov[:,0])&cov[:,3],deepgain=correct[:,3].astype(float)-correct[:,0],
       residual=~cov[:,1:3],continue_cov=(~cov[:,1:3])&cov[:,3,None],
       continue_gain=correct[:,3,None].astype(float)-correct[:,1:3])
@dataclass
class Predictor:
    center:np.ndarray
    scale:np.ndarray
    beta:np.ndarray
    binary:bool
    def __call__(self,inputs):
        z=np.clip((inputs-self.center)/self.scale,-5.,5.)
        a=z@self.beta[:-1]+self.beta[-1]
        return expit(a) if self.binary else a
def learn(x,y,weights,continuous=False):
    if x.ndim==3:
        weights=np.repeat(weights/2.,2)
        x=x.reshape(-1,x.shape[-1]);y=y.flatten()
    y=np.asarray(y,dtype=float)
    mu=np.average(x,0,weights=weights)
    sd=np.sqrt(np.average((x-mu)**2,0,weights=weights));sd[sd<1e-7]=1.
    z=np.c_[np.clip((x-mu)/sd,-5,5),np.ones(len(x))]
    penalty=8.
    if continuous:
        reg=np.eye(z.shape[1])*penalty;reg[-1,-1]=0.
        beta=np.linalg.solve(z.T@(weights[:,None]*z)+reg,z.T@(weights*y))
    else:
        def f(b):
            a=z@b;prior=b.copy();prior[-1]=0.
            return weights@np.logaddexp(0.,(1-2*y)*a)+.5*penalty*(prior@prior),z.T@(weights*(expit(a)-y))+penalty*prior
        fit=minimize(f,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12})
        assert fit.success
        beta=fit.x
    return Predictor(mu,sd,beta,not continuous)
def fit_models(split=0):
    verify_hashes()
    tr=rows('dev');train_regions=data('geometry_train')
    seen={q['id'] for q in tr}
    assert len(seen)==128 and len(tr)==393
    assert not {q['id'] for q in train_regions}&seen
    gw=G.fit(train_regions)[0]
    gold=labels('dev',tr)
    prepared=[list(E.blocks(dict(q,S=q['cols'][0],O=q['cols'][1]),g)) for q,g in zip(tr,gold)]
    w=E.fit_decoder(prepared,np.arange(len(tr)))
    oof=[None]*len(tr);fold=E.fold_for(tr,split)
    for f in range(5):
        idx=np.flatnonzero(fold!=f)
        val=np.flatnonzero(fold==f)
        assert not {tr[i]['id'] for i in idx}&{tr[i]['id'] for i in val}
        v=E.fit_decoder(prepared,idx)
        for i in val:oof[i]=states(tr[i],v,gw)
    y=gold_targets(tr,oof,gold)
    count=Counter(r['id'] for r in tr)
    weight=np.array([1/count[r['id']] for r in tr])
    models={}
    for check in (False,True):
        x,side=stack_features(tr,gw,check)
        for target in ['risk','miss','rescue','gain','deep','deepgain']:
            feats=x if y[target].ndim==1 else side
            models[check,target]=learn(feats,y[target],weight,'gain' in target)
    for update in (False,True):
        x=second_features(side,oof) if update else side
        for target in ['residual','continue_cov','continue_gain']:
            models[update,target]=learn(x,y[target],weight,'gain' in target)
    w.flags.writeable=False;gw.flags.writeable=False
    return w,gw,models
def evaluate_signals(rs,gw,models,check):
    x,side=stack_features(rs,gw,check)
    return {t:models[check,t](x if t in ('risk','deep','deepgain') else side)
            for t in ('risk','miss','rescue','gain','deep','deepgain')}
def second(rs,gw,models,first,observed,update):
    x=stack_features(rs,gw,True)[1][np.arange(len(rs)),first-1]
    if update:x=np.c_[x,np.stack([s.extra for s in observed])]
    return {t:models[update,t](x) for t in ('residual','continue_cov','continue_gain')}
