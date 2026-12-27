"""Costed choices over cached visual evidence. No test answers in the inference functions."""
from model import *
from scipy.special import softmax, logsumexp
COSTS=(0.,.01,.025,.05,.10)
READS=np.array([0,1,1,2])
COUNTS=(40,80,120,160,240,320)
def hashes(rs):
    return np.array([int(hashlib.sha256(('reopen-v6-'+q['key']).encode()).hexdigest()[:13],16) for q in rs])
def rankpick(s,k,tie):
    a=np.zeros(len(s),bool)
    a[np.lexsort((tie,-s))[:k]]=True
    return a
def sidepick(pred,tie):
    a,b=pred.T
    return np.where(a==b,1+tie%2,np.where(a>b,1,2))
@dataclass
class Classifier:
    mu:np.ndarray
    sd:np.ndarray
    beta:np.ndarray
    def __call__(self,x):
        z=np.clip((x-self.mu)/self.sd,-5.,5.)
        return softmax(z@self.beta[:-1]+self.beta[-1],axis=-1)
def multinomial(x,y,wt):
    if x.ndim==3:
        x=x.reshape(-1,x.shape[2]);y=y.reshape(-1)
        wt=np.repeat(wt/2.,2)
    dest=np.eye(3)[y.astype(int)+1] # harm, same correctness, repair
    mu=np.average(x,axis=0,weights=wt)
    sd=np.sqrt(np.average((x-mu)**2,0,weights=wt));sd[sd<1.e-7]=1.
    design=np.c_[np.clip((x-mu)/sd,-5.,5.),np.ones(len(y))]
    def f(vec):
        v=vec.reshape(-1,3);gain=design@v
        prior=v.copy();prior[-1]=0
        loss=wt@(logsumexp(gain,axis=1)-(dest*gain).sum(1))+4.*np.sum(prior**2)
        grad=design.T@(wt[:,None]*(softmax(gain,axis=1)-dest))+8.*prior
        return loss,grad.ravel()
    fit=minimize(f,np.zeros(design.shape[1]*3),method='L-BFGS-B',jac=True,
                 options={'ftol':1.e-12,'maxiter':400})
    assert fit.success
    return Classifier(mu,sd,fit.x.reshape(-1,3))
def net(p):return p[...,2]-p[...,0]
def train(rep=0):
    verify_hashes()
    dev=rows('dev');g=labels('dev',dev)
    reg=data('geometry_train')
    assert not {q['id'] for q in dev}&{q['id'] for q in reg}
    gw=G.fit(reg)[0]
    prepared=[list(E.blocks(dict(q,S=q['cols'][0],O=q['cols'][1]),z)) for q,z in zip(dev,g)]
    w=E.fit_decoder(prepared,np.arange(len(dev)))
    fold=E.fold_for(dev,rep)
    observations=[None]*len(dev)
    for j in range(5):
        tr=np.flatnonzero(fold!=j);ev=np.flatnonzero(fold==j)
        assert not {dev[i]['id'] for i in tr}&{dev[i]['id'] for i in ev}
        v=E.fit_decoder(prepared,tr)
        for i in ev:observations[i]=states(dev[i],v,gw)
    y=gold_targets(dev,observations,g)
    freq=Counter(r['id'] for r in dev)
    wt=np.array([1/freq[r['id']] for r in dev])
    x,a=stack_features(dev,gw,True);b=second_features(a,observations)
    ms={};summary=[]
    for name,z,label in [('double',x,y['deepgain']),('first',a,y['gain']),
                          ('pre',a,y['continue_gain']),('post',b,y['continue_gain'])]:
        ms[name]=multinomial(z,label,wt)
        ms[name+'_ridge']=learn(z,label,wt,continuous=True)
        for j,vals in enumerate([label] if label.ndim==1 else label.T):
            summary.append(dict(split=rep,model=name,role='both' if label.ndim==1 else MODES[j+1],n=len(vals),
                         fix=(vals==1).sum(),damage=(vals==-1).sum(),no_effect=(vals==0).sum()))
    ms['risk']=learn(x,y['risk'],wt)
    ms['miss']=learn(a,y['miss'],wt)
    ms['residual']=learn(b,y['residual'],wt)
    for coef in (w,gw):coef.flags.writeable=False
    return w,gw,ms,summary
def before(rs,gw,ms):
    x,a=stack_features(rs,gw,True)
    tie=hashes(rs)
    first=sidepick(ms['miss'](a),tie)
    signal=dict(risk=ms['risk'](x),estimate=ms['double'](x),ridge=ms['double_ridge'](x),
                gap=-np.array([max(r['B'][1],r['R'][1]) for r in rs]),
                one=ms['first'](a),one_ridge=ms['first_ridge'](a),
                first=first,ties=tie,pre=ms['pre'](a),pre_ridge=ms['pre_ridge'](a))
    return signal
def initial_plan(signal,cost,options='all'):
    n=len(signal['first'])
    u=net(signal['one'])-cost
    v=net(signal['estimate'])-2*cost
    # Stop has priority at equality. This function never sees outcomes after a search.
    if options=='double':return (v>0).astype(int)*3
    if options=='one':return np.column_stack([np.zeros(n),u]).argmax(1)
    if options=='all':return np.column_stack([np.zeros(n),u,v]).argmax(1)
    raise ValueError
def open_first(q,j,w,gw):
    return score(*view(q,j),j,w,gw)
def after(rs,gw,models,first,chosen):
    ids=np.arange(len(rs))
    side=stack_features(rs,gw,True)[1][ids,first-1]
    joint=np.c_[side,np.array([s.extra for s in chosen])]
    return dict(post=models['post'](joint),post_ridge=models['post_ridge'](joint),
                residual=models['residual'](joint),observed=joint)
def sequential_start(rs,w,gw,ms,plan,first):
    # Evaluate only the first action authorized by the plan. No search for immediate stops.
    role=np.where(plan==3,first,plan)
    sel=np.flatnonzero(role>0)
    values=np.zeros((len(rs),3));values[:,1]=1.
    if len(sel):
        seen=[open_first(rs[i],role[i],w,gw) for i in sel]
        values[sel]=after([rs[i] for i in sel],gw,ms,role[sel],seen)['post']
    return role,values
def decide(rs,w,gw,ms):
    a=before(rs,gw,ms)
    tie=a['ties'];f=a['first'];idx=np.arange(len(rs))
    fixed={'risk':a['risk'],'ridge':a['ridge'],'gap':a['gap'],'repair':a['estimate'][:,2],'net':net(a['estimate'])}
    primary={(name,k):rankpick(v,k,tie)*3 for name,v in fixed.items() for k in COUNTS}
    online={}
    for c in COSTS:
        plan=initial_plan(a,c)
        start,p=sequential_start(rs,w,gw,ms,plan,f)
        online[c,'double']=initial_plan(a,c,'double')
        online[c,'myopic']=initial_plan(a,c,'one')
        online[c,'plan']=plan
        online[c,'start']=start
        online[c,'revise']=np.where((start>0)&(net(p)>c),3,start)
        # Select the comparison cases by the same count; these are batch controls only.
        k=int((online[c,'double']==3).sum())
        for name in ['risk','ridge','gap','repair']:
            online[c,'match_'+name]=rankpick(fixed[name],k,tie)*3
    pre=a['pre'][idx,f-1]
    q=[open_first(r,j,w,gw) for r,j in zip(rs,f)]
    b=after(rs,gw,ms,f,q)
    vals={'pre':net(pre),'post':net(b['post']),'post_repair':b['post'][:,2],
          'post_ridge':b['post_ridge'],'residual':b['residual'],'pre_ridge':a['pre_ridge'][idx,f-1]}
    seq={};split={}
    for name,v in vals.items():seq[name]=np.where(rankpick(v,160,tie),3,f)
    for cost in COSTS:
        sel=vals['post']>cost
        for name in ('pre','post'):
            split[cost,name]=np.where(vals[name]>cost,3,f)
        for name in ('pre','post_repair','residual','post_ridge'):
            split[cost,'match_'+name]=np.where(rankpick(vals[name],int(sel.sum()),tie),3,f)
    return a,b,primary,online,seq,split
def outcomes(rs,w,gw,first):
    # Audit only. Policies and their outputs have been computed without access to the following table.
    obs=[states(q,w,gw) for q in rs]
    digest='\n'.join('|'.join([r['key'],MODES[j]]+[pair(t.choice) for t in z])
                      for r,j,z in zip(rs,first,obs))+'\n'
    assert hashlib.sha256(digest.encode()).hexdigest()==(P/'trajectories.sha256').read_text().strip()
    return obs
