import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from data import pairs,episodes
from dataclasses import dataclass
@dataclass(frozen=True)
class LR:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    def __call__(self,x):
        return np.clip((x-self.center)/self.scale,-6,6)@self.coef[:-1]+self.coef[-1]
def fit(x,y,w=None,pen=2.):
    if w is None:w=np.ones(len(y))
    assert len(x)==len(y)==len(w) and np.all(w>0) and len(set(y.tolist()))==2
    mu=np.average(x,0,w)
    sd=np.sqrt(np.average((x-mu)**2,0,w));sd[sd<1.e-9]=1
    feats=np.column_stack([np.clip((x-mu)/sd,-6,6),np.ones(len(x))])
    def obj(b):
        a=feats@b
        p=b.copy();p[-1]=0
        return w@np.logaddexp(0.,a*(1-2*y))+.5*pen*(p@p),feats.T@(w*(expit(a)-y))+pen*p
    r=minimize(obj,np.zeros(feats.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':250,'ftol':1e-11})
    assert r.success,r.message
    for z in (mu,sd,r.x):z.flags.writeable=False
    return LR(mu,sd,r.x)
def adapt(A,B):return abs(A-B)
def bank(d,tr):
    x,r,y=d['x'],d['ref'],d['y']
    # D and C have separate 8+1 coefficients. C is fitted on genuine contrasts only.
    D=fit(x[tr],y[tr])
    C=fit(np.vstack([x[tr]-z for z in (r[tr,0],r[tr,1],r[tr].mean(1))]),np.tile(y[tr],3),np.full(3*len(tr),1/3))
    t,u,w=pairs(d,tr)
    match=np.vstack([adapt(x[tr],r[tr,s]) for s in [0,1]])
    wrong=np.vstack([adapt(x[t],r[u,s]) for s in [0,1]])
    A=fit(np.vstack([match,wrong]),np.r_[np.ones(len(match)),np.zeros(len(wrong))],np.r_[np.ones(len(match)),np.tile(w,2)]/2)
    scale=np.std(np.vstack([x[tr]-r[tr,0],x[tr]-r[tr,1]]),0)
    return D,C,A,scale
def cues(ld,delta,match,scale):
    # The gate never receives the comparison expert's output before deciding.
    s=2*(ld>0)-1
    z=delta[:,:2]/scale[:2]
    return np.column_stack([abs(ld),match,abs(z),s[:,None]*z,np.sign(z[:,0]*z[:,1])])
def build(d,tr,ev):
    assert not set(d['names'][tr])&set(d['names'][ev])
    D,C,A,scale=bank(d,tr)
    x,r,y=d['x'],d['ref'],d['y']; ans=[]
    for env,s,i,f,g,w in episodes(d,ev):
        a=r[f,s];b=r[g,1-s]
        da=x[i]-a;db=x[i]-b
        la=A(abs(da));lb=A(abs(db));ld=D(x[i]);l1=C(da)
        # Store both potential outputs solely for offline learning and counterfactual scoring.
        q1=cues(ld,da,la,scale)
        for weighting in ['equal','learned']:
            frac=np.full(len(i),.5) if weighting=='equal' else expit(la-lb)
            avg=frac[:,None]*da+(1-frac[:,None])*db
            lf=C(avg)
            q2=cues(ld,avg,frac*la+(1-frac)*lb,scale)
            # Symmetric statistics of the two control observations.
            q2=np.column_stack([q2,abs(la-lb),abs(da[:,:2]-db[:,:2])/scale[:2]])
            # Half weight to the clean setting and a quarter each to the two stresses.
            ww=w*(.5 if env=='clean' else .25)/4
            ans.append(dict(env=env,order=s,pool=weighting,i=i,w=w,train_w=ww,y=y[i],ld=ld,l1=l1,lf=lf,q1=q1,q2=q2,alpha=frac))
    return ans
def cat(rows,key):return np.concatenate([q[key] for q in rows])
def gate(rows,feature,choice):
    x=cat(rows,feature);y=cat(rows,'y');w=cat(rows,'train_w')
    dd=cat(rows,'ld')>0;cc=cat(rows,choice)>0
    dis=dd!=cc
    return fit(x[dis],(cc[dis]==y[dis]).astype(float),w[dis],pen=4.)
def with_choice(r,c,p):
    early=np.where(c,r['l1'],r['ld'])
    return np.column_stack([r['q2'],c,abs(early),np.sign(early)*np.sign(r['ld']),p])
def state(rows,g1):
    for r in rows:
        p=g1(r['q1']);c=p>0
        early=np.where(c,r['l1'],r['ld']);r['early_choice']=c;r['early']=early
        # Only the selected answer, its confidence, choice and relation to the original answer.
        r['history']=with_choice(r,c,p)
def test_predictions(rows,g1,g2,gh):
    state(rows,g1)
    for r in rows:
        l=r['ld'];c=r['lf']
        prev=r['early_choice'];now=gh(r['history'])>0;nohist=g2(r['q2'])>0
        A=l>0;B=c>0
        use=lambda flag:np.where(flag,B,A)
        r['out']=dict(direct=A,contrast=B,early=r['early']>0,locked=use(prev),last_only=use(nohist),dynamic=use(now))
        r['initial']=prev;r['last']=now;r['stateless']=nohist
        # Hold the final expert scores fixed. Show the final gate a duplicate of
        # the first reference instead of the new evidence. Diagnostic distribution shift.
        old_only=r['history'].copy()
        old_only[:,:r['q1'].shape[1]]=r['q1']
        old_only[:,r['q1'].shape[1]:r['q2'].shape[1]]=0.
        r['blind_route']=gh(old_only)>0
        r['blind_pred']=use(r['blind_route'])
        # Intervene on the early action and its resulting prediction, keeping
        # the pre-action routing logit and the complete final evidence unchanged.
        r['forced']=[gh(with_choice(r,np.full_like(prev,action),r['history'][:,-1]))>0
                     for action in [False,True]]
        # No expert-switch effect is possible if expert answers agree, or if no switch occurred.
        assert np.array_equal(r['out']['locked']!=r['out']['dynamic'],(prev!=now)&(A!=B))
def runfold(d,j):
    fold=d['fold'];other=tuple(k for k in range(5) if k!=j)
    ix=lambda ks:np.flatnonzero(np.isin(fold,ks))
    # Inner cross-fits for both gates. Each training row's history is produced by
    # an early gate and experts that have never trained on its subject.
    inner=[]
    for k in other:
        rest=tuple(s for s in other if s!=k)
        early_training=[]
        for h in rest:
            early_training+=build(d,ix(tuple(z for z in rest if z!=h)),ix((h,)))
        g=gate(early_training,'q1','l1')
        ev=build(d,ix(rest),ix((k,)))
        state(ev,g);inner+=ev
    g1=gate(inner,'q1','l1');g2=gate(inner,'q2','lf');gh=gate(inner,'history','lf')
    test=build(d,ix(other),ix((j,)))
    test_predictions(test,g1,g2,gh)
    return test
