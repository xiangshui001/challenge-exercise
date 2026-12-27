"""Evidence and reversible decisions for a single two-role binding."""
from experts import *
from scipy.special import expit

ACTIONS=('keep','erase','erase_S','erase_O','a75','a50','a25')
COEF=((1.,1.,1.),(0.,0.,0.),(0.,1.,0.),(1.,0.,0.),(.75,.75,.75),(.5,.5,.5),(.25,.25,.25))
GRID=(0,4,5,6,1)
ROUTES=('SR','OR','R','SOR','SO')
METHODS=('keep','erase','dev_fixed','margin','gate','rank2','rank4')

@dataclass
class State:
    options:list
    attributes:np.ndarray
    cues:np.ndarray
    raw:tuple
    margin:tuple
    before:tuple
    def unique(self,n):
        return [self.options.index(pair) for pair in dict.fromkeys(self.options[:n])]

def pick_index(z,boxes,s,o):
    options=np.flatnonzero(z==z.max())
    if len(options)==1:return int(options[0])
    return int(min(options,key=lambda i:(tuple(boxes[s[i]]),tuple(boxes[o[i]]))))

def remember(b,obs,w):
    # Keep the first-stage scores separately so that each edit is reversible.
    if 'R' not in obs:
        z=decode(b,obs,w)
        return State([z]*len(ACTIONS),np.zeros((7,18)),np.zeros(4),tuple(b['B'][0]),(b['B'][1],0.),z)
    s,o,c=encode(b,obs)
    x=design(b,obs,c)
    weights=np.tile(w,(len(ACTIONS),1))
    weights[:,:6]*=np.repeat(np.array(COEF),2,1)
    scores=x@weights.T
    indices=[pick_index(z,b['boxes'],s,o) for z in scores.T]
    opts=[(int(s[k]),int(o[k])) for k in indices]
    i,j=indices[:2]
    # How much non-BIND evidence the alternative gains and how much BIND support it loses.
    other_gain=scores[j,1]-scores[i,1]
    prior_loss=(x[i,:6]-x[j,:6])@w[:6]
    assert prior_loss+1e-9>=other_gain>=-1.e-9
    before=decode(b,{k:v for k,v in obs.items() if k!='R'},w)
    mag=(b['B'][1],obs['R'][1])
    return State(opts,x[indices],np.array([np.sqrt(mag[0]),np.sqrt(mag[1]),other_gain,prior_loss]),
                 tuple(obs['R'][0]),mag,before)

def fixed_state(r,route,w):
    reader=Reader(r,budget=len(route))
    obs={k:reader.read(k) for k in route}
    assert ''.join(reader.log)==route
    return remember(reader.initial,obs,w)

@dataclass
class Model:
    mu:np.ndarray
    sd:np.ndarray
    coef:np.ndarray
    bias:float
    def __call__(self,x):
        return np.clip((x-self.mu)/self.sd,-6.,6.)@self.coef+self.bias

def logistic(x,y,wt,intercept,pen=4.):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);wt=np.asarray(wt,dtype=float)
    mu=np.average(x,0,weights=wt) if intercept else np.zeros(x.shape[1])
    sd=np.sqrt(np.average((x-mu)**2,0,weights=wt));sd[sd<1e-7]=1.
    z=np.clip((x-mu)/sd,-6.,6.) if intercept else (x-mu)/sd
    if intercept:z=np.c_[z,np.ones(len(z))]
    def objective(beta):
        prior=beta.copy()
        if intercept:prior[-1]=0.
        a=z@beta
        return wt@np.logaddexp(0.,(1.-2.*y)*a)+.5*pen*(prior@prior), z.T@(wt*(expit(a)-y))+pen*prior
    result=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',
                    options={'ftol':1e-12,'maxiter':250})
    assert result.success
    beta=result.x
    return Model(mu,sd,beta[:-1] if intercept else beta,beta[-1] if intercept else 0.)

@dataclass
class Rule:
    gate:Model
    rank:Model
    fixed:int
    stats:dict

def learn(states,gold):
    hits=np.array([[a in g for a in s.options] for s,g in zip(states,gold)])
    informative=hits[:,0]^hits[:,1]
    x=np.array([s.cues for s in states])
    y=hits[informative,1].astype(int)
    assert 0<y.sum()<len(y)
    gate=logistic(x[informative],y,np.ones(len(y)),True)
    # Pairwise ranking loss. Give each informative question a total weight of 1.
    differences=[];weights=[];num=0
    for s,g in zip(states,gold):
        ids=s.unique(4)
        pos=[k for k in ids if s.options[k] in g]
        neg=[k for k in ids if s.options[k] not in g]
        if not pos or not neg:continue
        num+=1
        for p in pos:
            for n in neg:
                differences.append(s.attributes[p]-s.attributes[n])
                weights.append(1./(len(pos)*len(neg)))
    # Each row is a correct-minus-incorrect contrast. The model has no intercept.
    rank=logistic(differences,np.ones(len(weights)),weights,False)
    count=hits.sum(0)
    fixed=max(GRID,key=lambda j:count[j])
    stats=dict(n=len(gold),**{ACTIONS[k]:count[k] for k in GRID},
               keep_only=int((hits[:,0]&~hits[:,1]).sum()),erase_only=int((~hits[:,0]&hits[:,1]).sum()),
               rank_train=num,chosen=ACTIONS[fixed])
    return Rule(gate,rank,fixed,stats)

def decide(s,rule):
    if rule is None:
        return dict.fromkeys(METHODS,0)
    def best(n):
        # All candidates are evaluated with the same pairwise utility. Ties retain the initial winner.
        ids=s.unique(n)
        return max(ids,key=lambda i:s.attributes[i]@(rule.rank.coef/rule.rank.sd))
    return dict(keep=0,erase=1,dev_fixed=rule.fixed,margin=int(s.margin[1]>s.margin[0]),
                gate=int(rule.gate(s.cues)>0),rank2=best(2),rank4=best(4))

def oof(tr,gd,prep,rep):
    folds=fold_for(tr,rep)
    states={route:[None]*len(tr) for route in ROUTES}
    for f in range(5):
        train_idx=np.flatnonzero(folds!=f)
        val_idx=np.flatnonzero(folds==f)
        assert not {tr[k]['id'] for k in train_idx}&{tr[k]['id'] for k in val_idx}
        v=fit_decoder(prep,train_idx)
        for j in val_idx:
            for route in ROUTES:
                states[route][j]=fixed_state(tr[j],route,v)
    rules={p:learn(states[p],gd) if 'R' in p else None for p in ROUTES}
    y=np.array([[states[p][i].options[0] in g for p in PAIRS] for i,g in enumerate(gd)],float)
    x=np.stack([init_features(base(r)) for r in tr])
    router={'pre':fit_gate(x,y)}
    for first in ROLES:
        h=np.stack([feedback(base(r),first,r[first]) for r in tr])
        router[first]=fit_gate(np.column_stack((x,h)),y)
    return rules,router

def route_actions(r,router,first,mode):
    b=base(r)
    x=init_features(b)
    if mode=='pre':p=choose(router['pre'](x),first)
    else:
        assert mode=='active'
        p=choose(router[first](np.r_[x,feedback(b,first,r[first])]),first)
    return first+p.replace(first,'')
