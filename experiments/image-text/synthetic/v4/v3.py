import itertools, collections, json, time, sys
from pathlib import Path
import numpy as np
from experiment import make_cases, Problem, soft, adaptive_rank
from run import init
from verify_neural import normalize
import torch
P=Path(__file__).parent

def load_scorer():
    model=torch.nn.Sequential(torch.nn.Linear(5,32),torch.nn.SiLU(),torch.nn.Linear(32,16),torch.nn.SiLU(),torch.nn.Linear(16,1));model.load_state_dict(torch.load(P/'local_scorer.pt',weights_only=True));model.eval();torch.set_num_threads(1)
    def infer(x):
        with torch.no_grad(): return torch.sigmoid(model(torch.from_numpy(x))).numpy().ravel()
    return infer

class Engine:
    def __init__(self,q,s,rng,sigma,rho=0):
        self.n=len(s['nodes']); self.q=q; self.D=[sorted(x) for x in init(q,s)]; V=normalize(rng.normal(size=(self.n,32)))
        self.keys=sorted(set((a,r) for a,r,b in s['edges']) & set((a,r) for i,r,j in q['edges'] for a in self.D[i])); self.R=len(self.keys); roles=sorted(set(r for a,r,b in q['edges'])); self.rolemap={r:i for i,r in enumerate(roles)}
        self.lookup=np.full((len(roles),self.n+1),self.R,int)
        for i,(a,r) in enumerate(self.keys):self.lookup[self.rolemap[r],a]=i
        bank={}; extra=np.random.default_rng(123456+int(rng.bit_generator.state['state']['state']%1000000000))
        for a,r,b in s['edges']:
            noise=rng.normal(0,sigma,(4,32)); noise=np.sqrt(1-rho)*noise+np.sqrt(rho)*extra.normal(0,sigma,(1,32)) if rho else noise
            bank[a,r]=normalize(V[b]+noise)
        c=np.array([bank[k] for k in self.keys])@V.T; d=32; rad=(c+np.sqrt(c*c+4*sigma*sigma*(d-1)))/2
        self.ll=(d-1)*np.log(rad)-(rad*rad-2*rad*c)/(2*sigma*sigma)-.5*np.log((d-1)/(rad*rad)+1/sigma**2);self.rho=rho
        adj=collections.defaultdict(set); out=collections.defaultdict(list)
        for a,r,b in q['edges']:adj[a].add(b);adj[b].add(a);out[a].append((a,r,b))
        seen=set();self.plans=[]
        for start in range(len(self.D)):
            if start in seen:continue
            comp={start};todo=[start]
            while todo:
                a=todo.pop()
                for b in adj[a]-comp:comp.add(b);todo.append(b)
            seen|=comp
            def closure(seeds):
                got=set(seeds); order=[]; queue=list(seeds)
                while queue:
                    a=queue.pop(0)
                    for _,r,b in out[a]:
                        order.append((a,self.rolemap[r],b))
                        if b not in got:got.add(b);queue.append(b)
                return got,order
            seeds=[];got=set()
            while got!=comp:
                a=max(sorted(comp-got),key=lambda x:(len(closure([x])[0]-got),-len(self.D[x])));seeds.append(a);got,_=closure(seeds)
            _,order=closure(seeds);vals=np.array(list(itertools.product(*(self.D[a] for a in seeds))),int).reshape(-1,len(seeds));valid={a:np.isin(np.arange(self.n+1),self.D[a]) for a in comp};self.plans.append((seeds,vals,order,valid))
    def probs(self,count):
        z=(self.ll*(np.arange(4)[None,:]<count[:,None])[:,:,None]).sum(1)/(1+(count[:,None]-1)*self.rho);z-=z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)
    def samples(self,p,U):
        x=(U[:,:,None]>p.cumsum(1)[None,:,:]).sum(2);return np.concatenate([np.minimum(x,self.n-1),np.full((len(x),1),self.n,int)],1)
    def truth(self,X):
        n=len(X); total=np.ones(n,bool); near=np.ones(n,float); rows=np.arange(n)[:,None]
        for seeds,vals,order,valid in self.plans:
            k=len(vals); ass={a:np.broadcast_to(vals[:,j],(n,k)) for j,a in enumerate(seeds)}; num=np.zeros((n,k),float); ok=np.ones((n,k),bool)
            for a,r,b in order:
                target=X[rows,self.lookup[r,ass[a]]]; match=valid[b][target]
                if b in ass:match &= target==ass[b]
                else:ass[b]=target
                ok &=match;num+=match
            total &=ok.any(1)
            if order:near*=num.max(1)/len(order)
        return total,near
    def estimate(self,p,U):return self.truth(self.samples(p,U))[0].mean()
    def rank(self,p,U,count):
        X=self.samples(p,U);truth,near=self.truth(X); y=.65*truth+.35*near**3;y-=y.mean();entropy=-(p*np.log(np.maximum(p,1e-30))).sum(1);rel=np.zeros(self.R)
        for i in range(self.R):
            x=X[:,i];n=np.bincount(x,minlength=self.n);z=np.bincount(x,weights=y,minlength=self.n);rel[i]=np.sum(z*z/(n+8))/len(y)
        return (rel+.00015*entropy/np.log(self.n))/np.sqrt(count)

def run_case(name,s,q,y,seed,idx,sig,rho,infer):
    obs_seed=seed*100000+idx//2 if name.startswith('chain') else seed*100000+idx
    e=Engine(q,s,np.random.default_rng(obs_seed),sig,rho);R=e.R;budget=int(np.ceil(R/2));rng=np.random.default_rng(seed*10000+idx);U=rng.random((128,R));Ufinal=rng.random((512,R));count=np.ones(R,int)
    result={'group':name,'label':bool(y),'index':idx,'rows':R,'budget':budget,'initial':float(e.estimate(e.probs(count),Ufinal))}
    true={(a,r):b for a,r,b in s['edges']};assert bool(e.truth(np.array([[true[k] for k in e.keys]+[e.n]]))[0][0])==y
    if not rho:
        pro=Problem(q,s,np.random.default_rng(obs_seed),sig,infer,1,0);c=pro.count.copy();F=pro.factors(c);_,D=soft(pro,F)
        for k in [(budget+1)//2,budget-(budget+1)//2]:
            for key in adaptive_rank(pro,F,D,c)[:k]:c[key]+=1
            F=pro.factors(c);_,D=soft(pro,F)
        result['v2']=bool(pro.exact(F))
    for arm in ['entropy','relevance','all3']:
        c=count.copy()
        if arm=='all3':c[:]=3
        else:
            for k in [(budget+1)//2,budget-(budget+1)//2]:
                if not k:continue
                p=e.probs(c);rank=-(p*np.log(np.maximum(p,1e-30))).sum(1)/np.sqrt(c) if arm=='entropy' else e.rank(p,U,c);rank[c>=4]=-np.inf;c[np.argsort(-rank,kind='stable')[:k]]+=1
        result[arm]=float(e.estimate(e.probs(c),Ufinal));result[arm+'_reads']=int(c.sum()-R)
    return result

def main():
    seed=int(sys.argv[1]);sig=float(sys.argv[2]);rho=float(sys.argv[3]) if len(sys.argv)>3 else 0.;infer=load_scorer();start=time.time();cases=make_cases(seed);raw=[]
    for idx,(name,s,q,y) in enumerate(cases):
        raw.append(run_case(name,s,q,y,seed,idx,sig,rho,infer))
        if (idx+1)%60==0:print(seed,sig,rho,idx+1,round(time.time()-start,1),flush=True)
    (P/f'raw_{seed}_{sig}_{rho}.json').write_text(json.dumps(raw));print('done',time.time()-start,flush=True)
if __name__=='__main__':main()
