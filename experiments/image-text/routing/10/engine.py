"""Stepwise inference on sealed image-text readouts. Roles 0/1 = S/O, sources 0/1 = B/R."""
from model import *
from scipy.stats import binomtest
SRC='BR'
ROLE='SO'
PATHS=('BB','BR','RB','RR')
LINKS=np.array([[0,1,2,3],[0,2,1,3]])
def path_id(order,one,two):
    return LINKS[order,2*one+two]
def rnd(v):return round(float(v),7)
def compare(new,old):
    fix=int((new&~old).sum());harm=int((old&~new).sum())
    p=binomtest(fix,fix+harm).pvalue if fix+harm else 1.
    return dict(right=int(new.sum()),reference=int(old.sum()),fix=fix,harm=harm,net=fix-harm,p=rnd(p))
def interval(new,old):
    # Equivalent to resampling individual image IDs with replacement.
    z=new.astype(int)-old.astype(int)
    count=np.bincount(z+1,minlength=3)
    s=np.random.default_rng(81133).multinomial(len(z),count/len(z),size=20000)
    lo,hi=np.quantile((s[:,2]-s[:,0])*100/len(z),[.025,.975])
    return dict(delta_pp=rnd(100*z.mean()),lo=rnd(lo),hi=rnd(hi))

def options(q,cols,opened):
    initial=set(displayed(q));old=local_ids(q)
    ids=[{i for i,v in col.items() if v>0}|old[k] for k,col in enumerate(cols)]
    return tuple(sorted(initial|{(s,o) for s in ids[0] for o in ids[1] if s!=o and
         (len(opened)==2 or s not in old[0] or o not in old[1])}))

def visual(q,cols,pool,w,gw):
    s,o=np.array(pool).T
    z=G.geom(q['boxes'],s,o)@gw
    for j,ids in enumerate([s,o]):
        v=np.array([cols[j][k] for k in ids])
        a,b,c=w[12+3*j:15+3*j]
        z=z+(v==1)*a+(v>0)*b+np.where(v>0,(6.-v)/5.,0.)*c
    return z

@dataclass(frozen=True)
class Part:
    role:int
    source:int
    proposal:tuple
    match:float
    joint:float
    def apply(self,pool):
        j=self.role
        return np.array([float(t[j]==self.proposal[j])*self.match+float(t==self.proposal)*self.joint for t in pool])
def activate(q,w,role,src):
    # Read only the chosen source and one role. Save two scalar coefficients for reuse.
    xyz,gap=q[SRC[src]]
    offset=src*6
    match=w[offset+2*role]+np.sqrt(gap)*w[offset+2*role+1]
    joint=(w[offset+4]+np.sqrt(gap)*w[offset+5])*.5
    return Part(role,src,tuple(xyz),match,joint)

def column(q,j,ranks):
    old=local_ids(q)[j]
    other=[v for k,v in ranks.items() if k not in old and v>0]
    return np.array([np.log1p(len(other)),sum(v==1 for v in other),min(other,default=6),
                     sum(v<=2 for v in other),float(bool(other))])
def best(q,pool,z):
    s=sorted(range(len(pool)),key=lambda k:(-z[k],tuple(q['boxes'][pool[k][0]]),tuple(q['boxes'][pool[k][1]]),k))
    i=s[0]
    return pool[i],float(z[i]),float(z[i]-z[s[1]]) if len(s)>1 else 0.
def observe(q,cols,pool,shared,part):
    z=shared+part.apply(pool)
    cur,hi,gap=best(q,pool,z)
    a,b=displayed(q);j=part.role;old=local_ids(q)[j]
    orig=max(x for x,p in zip(z,pool) if p==a or p==b)
    v=np.array([hi,gap,hi-orig,int(cur==a),int(cur==b),
                int(cur[j]==a[j]),int(cur[j]==b[j]),int(cur[j] not in old),
                int(cur[1-j]==a[1-j]),int(cur[1-j]==b[1-j]),
                cols[j][cur[j]],cols[1-j][cur[1-j]]],float)
    return cur,v
def final(q,pool,shared,parts):
    # Canonical arithmetic order for the two stored parts is independent of read order.
    ps=sorted(parts,key=lambda v:v.role)
    assert [v.role for v in ps]==[0,1]
    z=shared+ps[0].apply(pool)+ps[1].apply(pool)
    return best(q,pool,z)[0]
@dataclass
class Trial:
    x:np.ndarray
    added:np.ndarray
    feedback:np.ndarray
    intermediate:tuple
    answers:tuple
    sizes:tuple
    final_pool:tuple
def potential(r,w,gw):
    """Full factorial table, for training or offline audits only. Never passed to the live router."""
    q,local=view(r,0)
    x=local_features(r,gw)[0]
    p=[[activate(q,w,j,a) for a in (0,1)] for j in (0,1)]
    seen=[];feedback=[];extras=[];sizes=[]
    for j in [0,1]:
        q,col=view(r,j+1)
        interim=options(q,col,[j]);sizes.append(len(interim))
        shared=visual(q,col,interim,w,gw)
        y=[observe(q,col,interim,shared,m) for m in p[j]]
        seen.append(tuple(t[0] for t in y));feedback.append([t[1] for t in y])
        extras.append(column(q,j,col[j]))
    q,col=view(r,3)
    pool=options(q,col,[0,1]);shared=visual(q,col,pool,w,gw)
    answers=tuple(final(q,pool,shared,[i,k]) for i in p[0] for k in p[1])
    return Trial(x,np.array(extras),np.array(feedback),tuple(seen),answers,tuple(sizes+[len(pool)]),pool)
def stack(ts):
    return (np.stack([v.x for v in ts]),np.stack([v.added for v in ts]),np.stack([v.feedback for v in ts]))
def judge(ts,gold):
    return np.array([[p in g for p in v.answers] for v,g in zip(ts,gold)])
@dataclass
class Ridge:
    mu:np.ndarray
    sd:np.ndarray
    beta:np.ndarray
    def __call__(self,x):
        z=np.clip((x-self.mu)/self.sd,-5.,5.)
        return z@self.beta[:-1]+self.beta[-1]
def fit(x,y,wt):
    mu=np.average(x,0,weights=wt)
    sd=np.sqrt(np.average((x-mu)**2,0,weights=wt));sd[sd<1.e-7]=1.
    z=np.c_[np.clip((x-mu)/sd,-5.,5.),np.ones(len(x))]
    reg=8.*np.eye(z.shape[1]);reg[-1,-1]=0.
    v=np.linalg.solve(z.T@(wt[:,None]*z)+reg,z.T@(wt[:,None]*y))
    return Ridge(mu,sd,v)
def arg(z):
    # Fixed tie priority RR, RB, BR, BB when choosing a full schedule. For a single role prefer R.
    return z.shape[-1]-1-z[...,::-1].argmax(-1)
def prep():
    verify_hashes()
    dev=rows('dev');gd=labels('dev',dev);geom=data('geometry_train')
    assert len(dev)==393 and len(set(r['id'] for r in dev))==128
    assert not {r['id'] for r in dev}&{r['id'] for r in geom}
    gw=G.fit(geom)[0]
    raw=[list(E.blocks(dict(r,S=r['cols'][0],O=r['cols'][1]),g)) for r,g in zip(dev,gd)]
    w=E.fit_decoder(raw,np.arange(len(raw)))
    w.flags.writeable=False;gw.flags.writeable=False
    return w,gw,dev,gd,raw
def oof(dev,gold,raw,gw,rep):
    folds=E.fold_for(dev,rep);ts=[None]*len(dev)
    for k in range(5):
        tr=np.flatnonzero(folds!=k);ev=np.flatnonzero(folds==k)
        assert not {dev[i]['id'] for i in tr}&{dev[i]['id'] for i in ev}
        w=E.fit_decoder(raw,tr)
        for i in ev:ts[i]=potential(dev[i],w,gw)
    count=Counter(r['id'] for r in dev);wt=np.array([1./count[r['id']] for r in dev])
    return ts,judge(ts,gold),wt

def fit_models(ts,y,wt):
    x,h,v=stack(ts)
    target=y-y.mean(axis=1,keepdims=True)
    m={'plan':fit(x,target,wt),'late':fit(np.c_[x,h[:,0],h[:,1]],target,wt)}
    for j in (0,1):
        obs=np.c_[x,h[:,j]]
        m[j,'evidence']=fit(obs,target,wt)
        for a in (0,1):
            m[j,a]=fit(np.c_[obs,v[:,j,a]],target,wt)
    return m
def delta(m,j,a,mode,x,h,v=None):
    inp=np.concatenate([x,h],axis=-1)
    if mode=='feedback':out=m[j,a](np.concatenate([inp,v],axis=-1))
    elif mode=='evidence':out=m[j,'evidence'](inp)
    else:raise ValueError
    return out[...,path_id(j,a,1)]-out[...,path_id(j,a,0)]
def policies(m,ts,j):
    x,h,v=stack(ts);n=len(x);i=np.arange(n)
    logits=m['plan'](x)
    plan=arg(logits);one=LINKS[j,plan]//2
    result={name:np.full(n,t,int) for t,name in enumerate(PATHS)}
    result.update(plan=plan,same=3*arg(logits[:,[0,3]]),lock=3*one,
                  late=arg(m['late'](np.c_[x,h[:,0],h[:,1]])))
    for mode in ['evidence','feedback']:
        for flip in ([False,True] if mode=='feedback' else [False]):
            a=1-one if flip else one
            d=np.zeros(n)
            for b in (0,1):
                sub=np.flatnonzero(a==b)
                d[sub]=delta(m,j,b,mode,x[sub],h[sub,j],v[sub,j,b] if mode=='feedback' else None)
            result['flip' if flip else mode]=path_id(j,a,(d>=0).astype(int))
    return result

def play(r,w,gw,m,j,mode,trace=None):
    """Live two-step policy. No counterfactual branch or unpublished column is evaluated."""
    if trace is None:trace=[]
    x=local_features(r,gw)[0]
    bank=Access(r,(j,1-j));q=bank.q;cols=list(bank.local)
    plan=int(arg(m['plan'](x)))
    a,b=divmod(int(LINKS[j,plan]),2)
    if mode in PATHS:a,b=divmod(int(LINKS[j,PATHS.index(mode)]),2)
    elif mode=='same':a=b=int(arg(m['plan'](x)[[0,3]]))
    elif mode=='lock':b=a
    elif mode=='flip':a=1-a
    else:assert mode in ('plan','feedback','evidence')
    trace.append('pick'+ROLE[j]+SRC[a])
    t1=activate(q,w,j,a)
    cols[j]=bank.open(j);trace.append('read'+ROLE[j])
    pool=options(q,cols,bank.actual)
    z=visual(q,cols,pool,w,gw)
    cur,signal=observe(q,cols,pool,z,t1)
    trace.append('score'+ROLE[j])
    if mode in ('feedback','flip','evidence'):
        D=delta(m,j,a,'feedback' if mode=='flip' else mode,x,column(q,j,cols[j]),signal)
        b=int(D>=0)
    trace.append('pick'+ROLE[1-j]+SRC[b])
    t2=activate(q,w,1-j,b)
    cols[1-j]=bank.open(1-j);trace.append('read'+ROLE[1-j])
    last=options(q,cols,bank.actual);total=visual(q,cols,last,w,gw)
    guess=final(q,last,total,[t1,t2])
    trace.append('score'+ROLE[1-j])
    assert bank.actual==[j,1-j]
    return int(path_id(j,a,b)),cur,guess
