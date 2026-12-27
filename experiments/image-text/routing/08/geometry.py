"""Unmodified geometry scoring functions from the previous audit."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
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

