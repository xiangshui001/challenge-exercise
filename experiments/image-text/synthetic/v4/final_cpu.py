"""Paired multi-path observation pilot; V3 graph solver and decision threshold unchanged."""
import sys,json,time
from pathlib import Path
import numpy as np
from v3 import Engine, make_cases, normalize
P=Path(__file__).parent
THRESHOLD=3/512

def likelihood(c,sigma):
    d=32;rad=(c+np.sqrt(c*c+4*sigma*sigma*(d-1)))/2
    return (d-1)*np.log(rad)-(rad*rad-2*rad*c)/(2*sigma*sigma)-.5*np.log((d-1)/(rad*rad)+1/sigma**2)

def banks(e,s,seed,sigma):
    rng=np.random.default_rng(seed);V=normalize(rng.normal(size=(e.n,32)));target={(a,r):b for a,r,b in s['edges']};shape=(e.R,1,32)
    global_noise=rng.normal(size=shape);path0=rng.normal(size=shape);path1=rng.normal(size=shape);fresh=rng.normal(size=(e.R,4,32))
    common=np.sqrt(.2)*global_noise;left=np.sqrt(.3)*path0;right=np.sqrt(.3)*path1
    same=normalize(V[[target[k] for k in e.keys],None,:]+sigma*(common+left+np.sqrt(.5)*fresh))
    cross=normalize(V[[target[k] for k in e.keys],None,:]+sigma*(common+np.where(np.arange(4)[None,:,None]%2==0,left,right)+np.sqrt(.5)*fresh))
    return likelihood(same@V.T,sigma),likelihood(cross@V.T,sigma)

def posterior(ll,count,alternate):
    z=np.zeros((ll.shape[0],ll.shape[2]));path=np.arange(4)%2 if alternate else np.zeros(4,int)
    for k in range(1,5):
        mask=count==k
        if not mask.any():continue
        R=np.where(path[:k,None]==path[None,:k],.5,.2);np.fill_diagonal(R,1)
        w=np.linalg.solve(R,np.ones(k))
        z[mask]=(ll[mask,:k,:]*w[None,:,None]).sum(1)
    z-=z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)

def main(seed):
    start=time.time();raw=[];cases=make_cases(seed)
    for idx,(group,s,q,y) in enumerate(cases):
        obs_seed=seed*100000+(idx//2 if group.startswith('chain') else idx)
        e=Engine(q,s,np.random.default_rng(obs_seed),.28,.5);R=e.R
        U=np.random.default_rng(seed*10000+idx).random((512,R));record={'group':group,'index':idx,'label':bool(y),'R':R}
        for sigma in [.28,.36]:
            ll0,ll1=banks(e,s,obs_seed,sigma);assert np.array_equal(ll0[:,0,:],ll1[:,0,:]);record[f'{sigma}_initial']=float(e.estimate(posterior(ll0,np.ones(R,int),False),U))
            for arm,ll in [('repeat',ll0),('cross',ll1)]:
                c=np.ones(R,int)
                for frac in [.5,2.]:
                    left=int(np.ceil(R*frac))-int(c.sum()-R)
                    while left:
                        k=min(left,max(1,int(np.ceil(R/4))),int((c<4).sum()));assert k>0
                        p=posterior(ll,c,arm=='cross');rank=-(p*np.log(np.maximum(p,1e-30))).sum(1)/np.sqrt(c);rank[c>=4]=-np.inf;c[np.argsort(-rank,kind='stable')[:k]]+=1;left-=k
                    key=f'{sigma}_{arm}_{frac}';record[key]=float(e.estimate(posterior(ll,c,arm=='cross'),U));record[key+'_reads']=int(c.sum()-R)
        raw.append(record)
        if (idx+1)%60==0:print(seed,idx+1,round(time.time()-start,1),flush=True)
    (P/f'raw_{seed}.json').write_text(json.dumps(raw));print('done',seed,time.time()-start,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
