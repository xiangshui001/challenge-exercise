"""Counterfactual readouts for a single, already activated sequence of two proposal experts."""
from engine import *
from dataclasses import replace
GRID=(0.,.25,.5,.75,1.)
# (early joint multiplier, later joint multiplier, early match multiplier)
ACTIONS={'clear':(0.,0.,1.),'drop_first':(0.,1.,1.),'drop_last':(1.,0.,1.),'keep':(1.,1.,1.),
         'quarter':(.25,.25,1.),'half':(.5,.5,1.),'three_quarters':(.75,.75,1.),
         'forget_first':(0.,1.,0.),'forget_first_and_clear':(0.,0.,0.)}
FOUR=tuple(ACTIONS)[:4]
TIED=('clear','quarter','half','three_quarters','keep')
SIX=FOUR+('forget_first','forget_first_and_clear')
@dataclass
class Frame:
    key:str
    order:int
    route:int
    cur:tuple
    pre:np.ndarray
    post:np.ndarray
    review:np.ndarray
    answers:dict
    pool:tuple
    baseline:np.ndarray
    early:np.ndarray
    late:np.ndarray
    match_first:np.ndarray
    def different(self):return self.answers['keep']!=self.answers['clear']
def before_features(q,j,u,v,h,sig):
    a,b=displayed(q)
    return np.r_[a[0]==b[0],a[1]==b[1],u.source,v.source,u.source==v.source,
                u.joint,v.joint,u.match,v.match,h,sig]
def current_features(pre,tail):
    return np.r_[pre,tail]
def frame(q,cols,j,u,v,cur,pre,post,pool,shared):
    later=1-j
    eq0=np.array([t==u.proposal for t in pool]);eq1=np.array([t==v.proposal for t in pool])
    me=np.array([t[j]==u.proposal[j] for t in pool])*u.match
    ml=np.array([t[later]==v.proposal[later] for t in pool])*v.match
    h0=eq0*u.joint;h1=eq1*v.joint
    base=shared+me+ml if j==0 else shared+ml+me
    # Stable ordering on tied logits, using exactly the eighth-round tie rule.
    order=sorted(range(len(pool)),key=lambda k:(tuple(q['boxes'][pool[k][0]]),tuple(q['boxes'][pool[k][1]]),k))
    def judge_score(z):
        k=order[int(np.argmax(z[order]))]
        gap=z[k]-np.partition(z,-2)[-2] if len(z)>1 else 0.
        return k,gap
    choices={};info={}
    for name,(s,t,g) in ACTIONS.items():
        if j==0:z=shared+(me*g+s*h0)+(ml+t*h1)
        else:z=shared+(ml+t*h1)+(me*g+s*h0)
        k,gap=judge_score(z)
        choices[name]=pool[k];info[name]=(k,gap)
    k,gk=info['keep'];d,gd=info['clear']
    def endpoint(i):
        pair0=pool[i]
        ranks=[cols[a][pair0[a]] for a in (0,1)]
        return np.array([eq0[i],eq1[i],pair0==cur,pair0[j]==cur[j],pair0[later]==cur[later],
                 shared[i],me[i],ml[i],*[(6-r)/5 if r else 0. for r in ranks]],float)
    a,b=displayed(q)
    x=np.r_[a[0]==b[0],a[1]==b[1],u.source,v.source,u.source==v.source,u.joint,v.joint,
            gk,gd,endpoint(k)-endpoint(d)]
    return Frame(q['key'],j,int(path_id(j,u.source,v.source)),cur,pre,post,x,choices,pool,base,h0,h1,me)

def inspect_training(r,t,w,gw):
    """Training only. Enumerate interventions for four paths under each order."""
    q,cols=view(r,3);pool=t.final_pool;shared=visual(q,cols,pool,w,gw)
    parts=[[activate(q,w,j,s) for s in [0,1]] for j in [0,1]]
    records=[]
    for j in (0,1):
        row=[]
        for code in range(4):
            a,b=divmod(int(LINKS[j,code]),2)
            u=parts[j][a];v=parts[1-j][b]
            pre=before_features(q,j,u,v,t.added[j],t.feedback[j,a])
            post=current_features(pre,t.added[1-j])
            state=frame(q,cols,j,u,v,t.intermediate[j][a],pre,post,pool,shared)
            assert state.answers['keep']==t.answers[code] and state.route==code
            row.append(state)
        records.append(row)
    return records
def training(dev,gd,raw,gw,rep):
    fold=E.fold_for(dev,rep);trials=[None]*len(dev);ex=[None]*len(dev)
    for k in range(5):
        tr=np.flatnonzero(fold!=k);val=np.flatnonzero(fold==k)
        assert not {dev[i]['id'] for i in tr}&{dev[i]['id'] for i in val}
        ww=E.fit_decoder(raw,tr)
        for i in val:
            trials[i]=potential(dev[i],ww,gw)
            ex[i]=inspect_training(dev[i],trials[i],ww,gw)
    freq=Counter(r['id'] for r in dev);wt=np.array([1/freq[r['id']] for r in dev])
    router=fit_models(trials,judge(trials,gd),wt)
    return router,ex
def make_fit(x,y,ids):
    count=Counter(ids);weight=np.array([1/count[t] for t in ids])
    return fit(x,y,weight)
def gate_fit(dev,gd,ex,j,rep):
    states=[s for trial in ex for s in trial[j]]
    ids=np.repeat([r['id'] for r in dev],4)
    gids=[g for g in gd for _ in PATHS]
    y=np.array([[s.answers[name] in g for name in ACTIONS] for s,g in zip(states,gids)],dtype=float)
    y0=y[:,0];changes=np.array([s.different() for s in states])
    vals=y[:,3]-y0;wt=Counter(ids)
    weights=np.array([1./wt[i] for i in ids])
    gv=np.array([weights@y[:,list(ACTIONS).index(a)] for a in TIED])
    models={'constant':TIED[int(np.argmax(gv))]}
    for field in ('pre','post','review'):
        x=np.stack([getattr(s,field) for s in states])
        subset=changes if field=='review' else np.ones(len(states),bool)
        models[field]=make_fit(x[subset],vals[subset,None],ids[subset])
    x=np.stack([s.post for s in states])
    for name,actions in [('four',FOUR),('six',SIX)]:
        outcomes=y[:,[list(ACTIONS).index(a) for a in actions]]
        models[name]=make_fit(x,outcomes-outcomes.mean(1,keepdims=True),ids)
    c=np.array([s.key for s in states])
    summary=dict(split=rep,first=ROLE[j],rows=len(ids),different=int(changes.sum()),
            different_queries=len(set(c[changes])),different_images=len(set(ids[changes])),
            clear_better=int((vals<0).sum()),keep_better=int((vals>0).sum()),
            decisive_queries=len(set(c[vals!=0])),decisive_images=len(set(ids[vals!=0])),
            neutral_different=int((changes&(vals==0)).sum()),
            **{a:rnd(v) for a,v in zip(TIED,gv)},best_constant=models['constant'])
    return models,summary

def inference(r,w,gw,router,gate,j,zero_history=False,force=None,trace=None):
    """No test labels. The first prediction is selected before the second column is accessed."""
    log=[] if trace is None else trace
    bank=Access(r,(j,1-j));q=bank.q;cols=list(bank.local)
    local=local_features(r,gw)[0]
    plan=int(arg(router['plan'](local))) if force is None else force
    a,b=divmod(int(LINKS[j,plan]),2)
    u=activate(q,w,j,a);log.append('first_expert')
    cols[j]=bank.open(j);log.append('first_read')
    pool=options(q,cols,bank.actual);shared=visual(q,cols,pool,w,gw)
    temp=replace(u,joint=0.) if zero_history else u
    cur,sig=observe(q,cols,pool,shared,temp)
    h=column(q,j,cols[j])
    if force is None:b=int(delta(router,j,a,'feedback',local,h,sig)>=0)
    v=activate(q,w,1-j,b);log.append('second_expert')
    pre=before_features(q,j,u,v,h,sig)
    pre_gain=float(gate['pre'](pre)[0]);log.append('predict_early')
    cols[1-j]=bank.open(1-j);log.append('second_read')
    post=current_features(pre,column(q,1-j,cols[1-j]))
    post_gain=float(gate['post'](post)[0])
    four=FOUR[int(np.argmax(gate['four'](post)))]
    six=SIX[int(np.argmax(gate['six'](post)))]
    log.append('predict_after')
    full=options(q,cols,bank.actual);z=visual(q,cols,full,w,gw)
    state=frame(q,cols,j,u,v,cur,pre,post,full,z);log.append('compute_options')
    gain=float(gate['review'](state.review)[0]) if state.different() else 0.
    chosen=dict(pre='keep' if pre_gain>0 else 'clear',post='keep' if post_gain>0 else 'clear',
                review='keep' if gain>0 else 'clear',four=four,six=six,constant=gate['constant'])
    log.append('review')
    assert bank.actual==[j,1-j]
    return state,chosen,(pre_gain,post_gain,gain)
