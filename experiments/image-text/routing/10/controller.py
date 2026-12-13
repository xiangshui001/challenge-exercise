"""Only the B/R bit crosses the interface to the terminal scorer."""
from engine import *
from scipy.optimize import minimize
TEMPERATURE=.10
LAMBDA=8.
METHODS=('fixed_B','fixed_R','margin','rank','plan','direct','mean','control','anchor',
         'silence','remove_new')
def image_weights(rs):
    counts=Counter(r['id'] for r in rs)
    return np.array([1./counts[r['id']] for r in rs])

@dataclass
class Observation:
    x:np.ndarray
    h:np.ndarray
    bags:tuple
    old:tuple
    orientation:tuple
    margin:int
    rank:int
def features(q,cols,j,x):
    """No final scoring parameters. Only role j has been fully exposed."""
    l=1-j
    A,B=displayed(q);old=local_ids(q)[j]
    fresh={k for k,v in cols[j].items() if v>0}-old
    indices=sorted(old|fresh)
    zs=[];eligible=[]
    for anchor in (A[l],B[l]):
        early=np.array([i for i in indices if i!=anchor],int)
        assert len(early)>0
        other=np.full(len(early),anchor)
        s,o=(early,other) if j==0 else (other,early)
        x0=G.geom(q['boxes'],s,o)
        rank=np.array([cols[j][a] for a in early])
        z1=np.column_stack([early==A[j],early==B[j],rank==1,rank>0,np.where(rank>0,(6-rank)/5.,0.)])
        zs.append(np.c_[x0,z1].astype(float))
        eligible.append(np.isin(early,list(old)))
        assert eligible[-1].any()
    if A[l]==B[l]:assert np.array_equal(zs[0],zs[1])
    return Observation(x,column(q,j,cols[j]),tuple(zs),tuple(eligible),
                       (A[0]==B[0],A[1]==B[1]),int(q['R'][1]>q['B'][1]),
                       int((cols[l][B[l]] or 6)<(cols[l][A[l]] or 6)))
def open_first(r,j,gw):
    x=local_features(r,gw)[0]
    bank=Access(r,(j,1-j));cols=list(bank.local)
    cols[j]=bank.open(j)
    return features(bank.q,cols,j,x),bank,cols
def common(r,cols,w,gw):
    pool=options(r,cols,[0,1])
    return pool,visual(r,cols,pool,w,gw)
def terminal(q,shared,pool,w,j,source):
    assert source in (0,1)
    p=activate(q,w,1-j,int(source))
    z=shared+p.apply(pool)
    return best(q,pool,z)[0],z
def audit_terminals(rs,w,gw,j):
    answers=[]
    for r in rs:
        q,cols=view(r,3)
        pool,total=common(q,cols,w,gw)
        answers.append(tuple(terminal(q,total,pool,w,j,a)[0] for a in (0,1)))
    return answers
def normalize(x,wt):
    mu=np.average(x,axis=0,weights=wt)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=wt));sd[sd<1e-7]=1
    return mu,sd
def transform(x,stat):return np.clip((x-stat[0])/stat[1],-5,5)
def pack(observations,wt):
    x=np.stack([np.r_[o.x,o.h] for o in observations])
    arrays=[z for o in observations for z in o.bags]
    counts=np.array([len(a) for a in arrays])
    sizes=np.repeat(wt/2.,2)/counts
    z=np.vstack(arrays);zweights=np.repeat(sizes,counts)
    xm,zm=normalize(x,wt),normalize(z,zweights)
    return np.c_[np.ones(len(x)),transform(x,xm)],transform(z,zm),counts,xm,zm
def logpool(scores,lens,start,gid):
    scaled=scores/TEMPERATURE
    high=np.maximum.reduceat(scaled,start)
    numer=np.exp(scaled-high[gid])
    mass=np.add.reduceat(numer,start)
    values=TEMPERATURE*(high+np.log(mass/lens))
    return values,numer/mass[gid]
@dataclass
class Module:
    xstat:tuple
    zstat:tuple
    beta:np.ndarray
    theta:np.ndarray
    mode:str
    def parts(self,obs,restrict=False):
        x=np.r_[1.,transform(np.r_[obs.x,obs.h],self.xstat)]
        branch=[]
        for z,keep in zip(obs.bags,obs.old):
            u=transform(z[keep] if restrict else z,self.zstat)@self.theta
            if self.mode=='mean':branch.append(u.mean())
            else:
                high=u.max()
                branch.append(high+TEMPERATURE*np.log(np.exp((u-high)/TEMPERATURE).mean()))
        return float(x@self.beta),float(branch[1]-branch[0])
def solve(obs,wt,y,only_linear=False):
    X,Z,lens,xstat,zstat=pack(obs,wt)
    n=len(obs);k=X.shape[1];start=np.cumsum(np.r_[0,lens[:-1]])
    gid=np.repeat(np.arange(2*n),lens);sign=np.tile([-1.,1.],n)
    avg=np.add.reduceat(Z,start,axis=0)/lens[:,None]
    linear=np.c_[X,avg[1::2]-avg[0::2]]
    penalty=LAMBDA*np.eye(linear.shape[1]);penalty[0,0]=0
    theta0=np.linalg.solve(linear.T@(wt[:,None]*linear)+penalty,linear.T@(wt*y))
    def make(v,name):
        a=v[:k].copy();b=v[k:].copy()
        a.flags.writeable=False;b.flags.writeable=False
        return Module(xstat,zstat,a,b,name)
    flat=make(theta0,'mean')
    def objective(v):
        vals,prob=logpool(Z@v[k:],lens,start,gid)
        pred=X@v[:k]+vals[1::2]-vals[0::2]
        err=pred-y;weighted=wt*err
        reg=v.copy();reg[0]=0.
        loss=0.5*(weighted@err+LAMBDA*(reg@reg))
        grad=np.r_[X.T@weighted,Z.T@(prob*(sign*np.repeat(weighted,2))[gid])]+LAMBDA*reg
        return loss,grad
    if only_linear:return objective,theta0
    sol=minimize(objective,theta0,method='L-BFGS-B',jac=True,
                options={'maxiter':400,'ftol':1.e-13,'gtol':1.e-8})
    assert sol.success,sol.message
    return make(sol.x,'control'),flat
@dataclass
class System:
    plan:Ridge
    direct:Ridge
    mean:Module
    control:Module
    anchor:Module
    def choose(self,obs):
        basic=float(self.plan(obs.x)[0]);direct=float(self.direct(np.r_[obs.x,obs.h])[0])
        offset,increment=self.control.parts(obs)
        a=dict(fixed_B=0,fixed_R=1,margin=obs.margin,rank=obs.rank,plan=int(basic>=0),direct=int(direct>=0),
             mean=int(sum(self.mean.parts(obs))>=0),control=int(offset+increment>=0),
             anchor=int(sum(self.anchor.parts(obs))>=0),silence=int(offset>=0),
             remove_new=int(sum(self.control.parts(obs,True))>=0))
        assert tuple(a)==METHODS
        return a,dict(plan=basic,direct=direct,base=offset,branch=increment,final=offset+increment)
def fit_system(rs,gold,obs,answers,j):
    wt=image_weights(rs)
    y=np.array([int(u[1] in g)-int(u[0] in g) for u,g in zip(answers,gold)],float)
    t=np.array([int(q['R'][0][1-j] in {p[1-j] for p in g})-int(q['B'][0][1-j] in {p[1-j] for p in g})
                 for q,g in zip(rs,gold)],float)
    x=np.stack([a.x for a in obs]);h=np.stack([a.h for a in obs])
    plan=fit(x,y[:,None],wt);base=fit(np.c_[x,h],y[:,None],wt)
    trained,mean=solve(obs,wt,y)
    anchor,_=solve(obs,wt,t)
    return System(plan,base,mean,trained,anchor),y,t
def oof_terminal(dev,raw,gw,trainids,rep):
    subset=[dev[i] for i in trainids];folds=E.fold_for(subset,rep)
    estimates=[[None]*len(subset) for _ in ROLE]
    for f in range(5):
        tr=trainids[folds!=f];hold=np.flatnonzero(folds==f)
        assert not {dev[i]['id'] for i in tr}&{subset[i]['id'] for i in hold}
        w=E.fit_decoder(raw,tr)
        for j in (0,1):
            preds=audit_terminals([subset[i] for i in hold],w,gw,j)
            for i,v in zip(hold,preds):estimates[j][i]=v
    assert all(None not in z for z in estimates)
    return estimates
def play(r,w,gw,j,system):
    """One forward run of the dedicated controller. The only consumed action is an integer."""
    o,bank,cols=open_first(r,j,gw)
    c,inc=system.control.parts(o)
    bit=int(c+inc>=0)
    cols[1-j]=bank.open(1-j)
    assert bank.actual==[j,1-j]
    pool,total=common(bank.q,cols,w,gw)
    return bit,terminal(bank.q,total,pool,w,j,bit)[0]
