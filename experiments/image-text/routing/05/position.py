"""Secondary geometry audit. No test labels are used by generation or search."""
from run import *
import experts
from scipy.special import expit
from scipy.optimize import minimize
from itertools import product
def geom(boxes,i,j):
    u=np.asarray(boxes)[i];v=np.asarray(boxes)[j]
    a=np.maximum(u[:,2:]-u[:,:2],1.e-5);b=np.maximum(v[:,2:]-v[:,:2],1.e-5)
    x=((u[:,:2]+u[:,2:])-(v[:,:2]+v[:,2:]))/(a+b)
    cross=np.maximum(0.,np.minimum(u[:,2:],v[:,2:])-np.maximum(u[:,:2],v[:,:2]))
    shared=cross.prod(1);aa=a.prod(1);bb=b.prod(1)
    return np.column_stack((x,np.abs(x),np.log(a/b),np.abs(np.log(a/b)),cross/np.minimum(a,b),
            shared/aa,shared/bb,shared/(aa+bb-shared),np.minimum(4.,np.sqrt((x*x).sum(1)))))
def examples(training):
    diffs=[];ps=[];weight=[];instances=0
    for r in training:
        names=r['names'];annotated=set(map(tuple,r['all_edges']))
        for a,p,b in r['all_edges']:
            pairs=[(j,b) for j,n in enumerate(names) if n==names[a] and j not in (a,b) and (j,p,b) not in annotated]
            pairs+=[(a,j) for j,n in enumerate(names) if n==names[b] and j not in (a,b) and (a,p,j) not in annotated]
            if not pairs:continue
            instances+=1
            i,j=np.array([(a,b)]+pairs).T
            z=geom(r['boxes'],i,j)
            diffs.extend(z[0:1]-z[1:]);ps.extend([p]*len(pairs));weight.extend([1./len(pairs)]*len(pairs))
    assert instances==1274 and len(ps)==3201
    return np.stack(diffs),np.array(ps),np.array(weight)

def fit(position_train):
    dx,p,weight=examples(position_train)
    scale=np.maximum(.01,np.sqrt(np.average(dx*dx,0,weights=weight)))
    z=dx/scale;preds=sorted(set(p));ix=np.array([preds.index(q)+1 for q in p])
    def train(full):
        n=len(preds)+1 if full else 1
        def loss(v):
            v=v.reshape(n,z.shape[1])
            logits=z@v[0]
            if full:logits+=np.sum(z*v[ix],1)
            err=-weight*expit(-logits)
            grad=5*v
            grad[0]+=z.T@err
            if full:np.add.at(grad,ix,err[:,None]*z)
            return weight@np.logaddexp(0.,-logits)+2.5*np.sum(v*v),grad.ravel()
        sol=minimize(loss,np.zeros(n*z.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1.e-12,'maxiter':300})
        assert sol.success
        return sol.x.reshape(n,z.shape[1])/scale
    pooled=train(False)[0];full=train(True)
    def lookup(p):
        return full[0]+full[1+preds.index(p)] if p in preds else full[0]
    return pooled,lookup

def frozen_weights():
    dev=load('dev');gold=labels('dev',dev)
    blocks=[]
    for row,g,r in zip(dev,gold,load('dev_boxes'),strict=True):
        assert r['id']==row['id']
        q=dict(row,boxes=r['boxes'],S=row['ranks']['adapted'][0],O=row['ranks']['adapted'][1])
        blocks.append(list(experts.blocks(q,g)))
    return experts.fit_decoder(blocks,np.arange(len(dev)))

def score_pool(q,boxes,beta,shared,lookup):
    b=dict(boxes=boxes,B=q['B'])
    cols=q['ranks']['adapted']
    obs=dict(S=cols[0],O=cols[1],R=q['R'])
    s,o,c=experts.encode(b,obs)
    w=beta.copy()
    if q['R'][1]>q['B'][1]:w[:6]=0.
    initial=experts.design(b,obs,c)@w
    geometry=geom(boxes,s,o)
    a,d=[tuple(q[k][0]) for k in ('B','R')]
    pools=[{a[k],d[k]} for k in (0,1)]
    expanded=[pools[k]|{i for i,t in enumerate(cols[k]) if t} for k in (0,1)]
    masks={'two':((s==a[0])&(o==a[1]))|((s==d[0])&(o==d[1])),
           'cross':np.isin(s,list(pools[0]))&np.isin(o,list(pools[1])),
           'top5':np.isin(s,list(expanded[0]))&np.isin(o,list(expanded[1]))}
    def choose(z,mask):
        ids=np.flatnonzero(mask&(z==z[mask].max()))
        k=int(ids[0]) if len(ids)==1 else min(ids,key=lambda j:(tuple(boxes[s[j]]),tuple(boxes[o[j]])))
        return (int(s[k]),int(o[k]))
    options={}
    for name,mask in masks.items():
        for source,score in [('base',initial),('shared',initial+geometry@shared),
                        ('relation',initial+geometry@lookup(q['predicates'][0]))]:
            options[name,source]=choose(score,mask)
    return options,(initial[masks['top5']],geometry[masks['top5']],list(zip(s[masks['top5']],o[masks['top5']])))
def trigger(q):
    t=run(q,mode='verify');k=t.log[0][0] if t.log else 0
    col=q['ranks']['adapted'][k]
    index=t.selected[k];pos=col[index]
    return t.selected,k,pos==0 or any(j!=index and 0<u<=pos for j,u in enumerate(col))
def fit_predict():
    for line in (P/'geom_inputs.sha256').read_text().splitlines():
        h,k=line.split();assert hashlib.sha256((P/k).read_bytes()).hexdigest()==h
    training=load('geometry_train')
    tests=load('test');coords=load('test_boxes')
    assert [q['id'] for q in tests]==[q['id'] for q in coords]
    assert not {r['id'] for r in training}&{r['id'] for r in tests+load('dev')}
    beta=frozen_weights()
    shared,lookup=fit(training)
    cache=[];traces=[]
    for q,r in zip(tests,coords):
        first,k,again=trigger(q)
        opts,extra=score_pool(q,r['boxes'],beta,shared,lookup)
        cache.append(extra)
        traces.append((first,k,again,opts))
    # Keep the distribution of predicate names. Change only their input to the geometry function.
    names=np.array([q['predicates'][0] for q in tests])
    choices=sorted(set(names))
    w=np.stack([lookup(p) for p in choices]).T
    perm=np.random.default_rng(333)
    j=np.array([choices.index(n) for n in names])
    orders=np.vstack([j]+[perm.permutation(j) for _ in range(1000)])
    shuffled=[]
    for t,(initial,x,items) in enumerate(cache):
        boxes=coords[t]['boxes']
        best=[]
        for p in choices:
            z=initial+x@lookup(p)
            ids=np.flatnonzero(z==z.max())
            k=min(ids,key=lambda i:(tuple(boxes[items[i][0]]),tuple(boxes[items[i][1]])))
            best.append(items[k])
        assert best[j[t]]==traces[t][3]['top5','relation']
        shuffled.append(np.array(best)[orders[:,t]])
    return tests,traces,shuffled

def evaluate():
    qs,traces,shuffle=fit_predict()
    gold=labels('test',qs)
    def correct(items):return np.array([p in g for p,g in zip(items,gold,strict=True)])
    def stats(items,ref):
        y=correct(items);x=correct(ref)
        return dict(correct=y.sum(),fix=(y&~x).sum(),harm=(~y&x).sum(),changed=sum(a!=b for a,b in zip(items,ref)),
                    net=int(y.sum())-int(x.sum()))
    current=[x[0] for x in traces]
    gate=np.array([x[2] for x in traces],bool)
    low=np.argsort([max(q['B'][1],q['R'][1]) for q in qs],kind='stable')
    weak=np.zeros(len(qs),bool);weak[low[:gate.sum()]]=True
    other=np.random.default_rng(915)
    rand=np.stack([other.permutation(gate) for _ in range(5000)])
    rows=[];out=[];stopping=[]
    for pool,source in traces[0][3]:
        guess=[q[3][pool,source] for q in traces]
        opened=np.array([p not in (tuple(q['B'][0]),tuple(q['R'][0])) for p,q in zip(guess,qs)])
        rows.append(dict(pool=pool,source=source,**stats(guess,current),open_answers=opened.sum(),
                  open_right=(opened&correct(guess)).sum()))
        if pool!='top5':continue
        for name,flag in [('never',np.zeros(len(qs),bool)),('suspect',gate),('low_gap',weak),('always',np.ones(len(qs),bool))]:
            pick=[g if a else p for g,a,p in zip(guess,flag,current)]
            stopping.append(dict(source=source,rule=name,reopen=flag.sum(),**stats(pick,current),random_mean='',random_lo='',random_hi=''))
        sims=np.where(rand,correct(guess),correct(current)).sum(1)
        stopping.append(dict(source=source,rule='random',reopen=gate.sum(),correct='',fix='',harm='',changed='',net='',
                 random_mean=round(sims.mean(),4),random_lo=np.quantile(sims,.025),random_hi=np.quantile(sims,.975)))
    for i,(q,t,g) in enumerate(zip(qs,traces,gold)):
        out.append(dict(key=q['key'],id=q['id'],first=pretty(t[0]),checked=roles(2)[t[1]],reopen=int(t[2]),
                   **{a+'_'+b:pretty(c) for (a,b),c in t[3].items()},
                   **{'ok_'+a+'_'+b:int(c in g) for (a,b),c in t[3].items()}))
    ys=np.stack([[tuple(x) in g for x in ys] for g,ys in zip(gold,shuffle)]).sum(0)
    save('shuffle_relation',[dict(actual=ys[0],mean=round(ys[1:].mean(),3),
             low=np.quantile(ys[1:],.025),high=np.quantile(ys[1:],.975),n=1000)])
    save('position',rows);save('reopen',stopping);save('expanded_cases',out)
    for f in ('position','reopen','shuffle_relation'):print((P/(f+'.csv')).read_text())
if __name__=='__main__':evaluate()
