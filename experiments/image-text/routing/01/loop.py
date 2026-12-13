"""Small two-expert recurrent classifier. Exact expected loss over 8 paths."""
import numpy as np
from scipy.special import expit
from itertools import product
H=6
D=10
W=D+H+1
paths=list(product([0,1],repeat=3))
def init(seed):
    rng=np.random.default_rng(seed)
    return dict(experts=rng.normal(0,.20,(2,W,H)),gate=rng.normal(0,.20,W),out=rng.normal(0,.35,H),bias=np.zeros(1))
def augment(X,h):
    return np.column_stack([X,h,np.ones(len(X))])
def trainloss(model,x,y):
    # Since the path depth is three, marginalize the hard choices exactly.
    # probs are stochastic policy weights only during training.
    E,g,v,b=[model[k] for k in ('experts','gate','out','bias')]
    n=len(x)
    tree=[];h=np.zeros((n,H));weight=np.ones(n);loss=0.
    for t in range(3):
        z=augment(np.repeat(x[:,t],2**t,axis=0),h)
        p=expit(z@g)
        values=np.tanh((z@E.transpose(1,0,2).reshape(W,-1)).reshape(-1,2,H))
        child=(h[:,None]+values).reshape(-1,H)
        prob=np.column_stack([1-p,p])
        mass=(weight[:,None]*prob).ravel()
        logit=child@v+b[0]
        label=np.repeat(y,2**(t+1))
        factor=(.2,.2,1.)[t]
        cost=factor*np.logaddexp(0.,(1-2*label)*logit)
        loss+=mass@cost/n
        d_logit=factor*mass*(expit(logit)-label)/n
        tree.append((z,p,prob,values,child,weight,cost,d_logit))
        h=child;weight=mass
    grad={k:np.zeros_like(m) for k,m in model.items()}
    future=0.;dh=0.
    for z,p,prob,values,child,w,cost,dl in tree[::-1]:
        grad['out']+=child.T@dl;grad['bias'][0]+=dl.sum()
        dh=dh+dl[:,None]*v
        pair=(cost+future).reshape(-1,2)
        future=(pair*prob).sum(1)
        dg=p*(1-p)*w*(pair[:,1]-pair[:,0])/n
        grad['gate']+=z.T@dg
        du=(1-values**2)*dh.reshape(-1,2,H)
        grad['experts']+=(z.T@du.reshape(len(z),-1)).reshape(W,2,H).transpose(1,0,2)
        dz=dg[:,None]*g+du.reshape(len(z),-1)@E.transpose(0,2,1).reshape(-1,W)
        dh=dh.reshape(-1,2,H).sum(1)+dz[:,D:D+H]
    for k in ('experts','gate','out'):
        loss+=.0005*np.sum(model[k]**2)
        grad[k]+=.001*model[k]
    return loss,grad
def fit(x,y,seed,steps=160):
    model=init(seed);rng=np.random.default_rng(1047+seed)
    m={k:0 for k in model};v=m.copy()
    for j in range(1,steps+1):
        batch=rng.choice(len(y),64,replace=False)
        _,grad=trainloss(model,x[batch],y[batch])
        for k in model:
            m[k]=.9*m[k]+.1*grad[k];v[k]=.999*v[k]+.001*grad[k]**2
            model[k]-=.015*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.999**j))+1.e-8)
    return model
def forward(model,x,kind='dynamic',plan=None):
    E,g,v,b=[model[k] for k in ('experts','gate','out','bias')]
    h=np.zeros((len(x),H));chosen=[];preds=[]
    for t in range(3):
        z=augment(x[:,t],h)
        route=(z@g>0).astype(int)
        if kind=='frozen' and t:route=chosen[0]
        elif kind=='no_history':route=(augment(x[:,t],np.zeros_like(h))@g>0).astype(int)
        elif kind=='forced':route=np.broadcast_to(np.asarray(plan)[...,t],(len(x),))
        else:assert kind in ('dynamic','frozen')
        for e in [0,1]:
            loc=route==e
            h[loc]+=np.tanh(z[loc]@E[e])
        chosen.append(route);preds.append(h@v+b[0])
    return np.column_stack(preds),np.column_stack(chosen)
def check_gradient():
    model=init(852);rng=np.random.default_rng(8)
    x=rng.normal(size=(5,3,D));y=np.asarray([1,0,1,1,0])
    loss,grad=trainloss(model,x,y)
    maxerr=0.
    for k,w in model.items():
        for idx in np.ndindex(w.shape):
            val=w[idx];eps=1e-5
            w[idx]=val+eps;plus=trainloss(model,x,y)[0]
            w[idx]=val-eps;minus=trainloss(model,x,y)[0];w[idx]=val
            maxerr=max(maxerr,abs((plus-minus)/(2*eps)-grad[k][idx]))
    assert maxerr<1e-7
    pred,path=forward(model,x)
    assert np.allclose(pred,forward(model,x,'forced',path)[0])
    print('parameters',sum(w.size for w in model.values()),'max gradient error',maxerr)
if __name__=='__main__':check_gradient()
