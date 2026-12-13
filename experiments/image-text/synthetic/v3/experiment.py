import json,time,random,collections,sys
from pathlib import Path
import numpy as np
import torch
from run import fixture,cycle_fixture,random_fixture,init,search
from verify_neural import normalize,independent_oracle,train as old_train
P=Path(__file__).parent

def train_local():
    rng=np.random.default_rng(731); n=50000; d=32
    V=normalize(rng.normal(size=(n,d))); W=normalize(rng.normal(size=(n,d))); y=rng.integers(0,2,n)
    C=np.where(y[:,None],V,W); K=rng.integers(1,5,n); sig=rng.uniform(.10,.22,(n,1,1)); O=normalize(V[:,None,:]+rng.normal(size=(n,4,d))*sig)
    X=np.empty((n,5),np.float32)
    for k in range(1,5):
        mask=K==k; o=O[mask,:k]; c=C[mask]; sim=np.einsum('nkd,nd->nk',o,c)
        X[mask]=np.stack([sim.mean(1),sim.max(1),sim.min(1),np.einsum('nd,nd->n',normalize(o.mean(1)),c),np.full(mask.sum(),k/4)],1)
    torch.manual_seed(51); torch.set_num_threads(1)
    model=torch.nn.Sequential(torch.nn.Linear(5,32),torch.nn.SiLU(),torch.nn.Linear(32,16),torch.nn.SiLU(),torch.nn.Linear(16,1)); opt=torch.optim.Adam(model.parameters(),lr=.003)
    X=torch.from_numpy(X); Y=torch.from_numpy(y.astype(np.float32)); r=np.random.default_rng(45)
    for _ in range(500):
        idx=r.integers(0,n-2000,512); loss=torch.nn.functional.binary_cross_entropy_with_logits(model(X[idx]).flatten(),Y[idx]);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        v=model(X[-2000:]).flatten(); acc=float(((v>0)==Y[-2000:].bool()).float().mean()); val=float(torch.nn.functional.binary_cross_entropy_with_logits(v,Y[-2000:]))
    torch.save(model.state_dict(),P/'local_scorer.pt'); weights=[(x.weight.detach().numpy(),x.bias.detach().numpy()) for x in model if isinstance(x,torch.nn.Linear)]
    def infer(x):
        for i,(w,b) in enumerate(weights):
            x=x@w.T+b
            if i<2:x=x/(1+np.exp(-np.clip(x,-60,60)))
        return 1/(1+np.exp(-np.clip(x[:,0],-60,60)))
    return infer,{'train_examples':48000,'validation_examples':2000,'val_accuracy':acc,'val_bce':val,'params':sum(p.numel() for p in model.parameters())}

class Problem:
    def __init__(self,q,s,rng,sigma,infer,w,b):
        self.D=[np.array(sorted(x),dtype=int) for x in init(q,s)]; V=normalize(rng.normal(size=(len(s['nodes']),32))); bank={}
        # Simulated independent observations; target indices are not supplied to scoring or read policy.
        for i,r,j in s['edges']:
            O=normalize(V[j]+rng.normal(0,sigma,(4,32))); sim=O@V.T; scores=[]
            for k in range(1,5):
                x=sim[:k]; z=normalize(O[:k].mean(0)[None])[0]@V.T
                feats=np.stack([x.mean(0),x.max(0),x.min(0),z,np.full(len(V),k/4)],1).astype(np.float32);scores.append(infer(feats))
            bank[i,r]=(np.stack(scores),1/(1+np.exp(-(w*sim[0]+b))))
        self.edges=[]; self.rows=set()
        for a,r,c in q['edges']:
            keys=[(int(i),r) for i in self.D[a]]; self.rows.update(k for k in keys if k in bank)
            # Cache all potential observations for speed; evaluation sees only the requested prefix.
            M=np.zeros((4,len(keys),len(self.D[c])),np.float32); old=np.zeros_like(M[0]);
            for i,k in enumerate(keys):
                if k in bank:M[:,i]=bank[k][0][:,self.D[c]];old[i]=bank[k][1][self.D[c]]
            self.edges.append((a,c,keys,M,old))
        self.rows=sorted(self.rows); self.count={k:1 for k in self.rows}
    def factors(self,count,old=False):
        F=[]
        for a,b,keys,M,O in self.edges:
            A=O if old else M[[count.get(k,1)-1 for k in keys],np.arange(len(keys))]
            if a==b:A=A*np.eye(len(A))
            F.append((a,b,A,keys))
        return F
    def exact(self,F):
        H=[]
        for a,b,M,_ in F:
            ii,jj=np.where(M>.5);H.append((a,b,set(zip(self.D[a][ii],self.D[b][jj]))))
        return search([set(x) for x in self.D],H)[0]

def soft(pro,F,steps=None):
    # Fuzzy max-min arc consistency. For a fixed threshold, equivalent to hard pruning.
    D=[np.ones(len(x),np.float32) for x in pro.D]
    if not all(len(x) for x in D):return 0.,D
    for _ in range(2*len(D)+2 if steps is None else steps):
        N=[x.copy() for x in D]
        for a,b,M,_ in F:
            N[a]=np.minimum(N[a],np.max(np.minimum(M,D[b][None,:]),axis=1))
            N[b]=np.minimum(N[b],np.max(np.minimum(M,D[a][:,None]),axis=0))
        if all(np.array_equal(a,b) for a,b in zip(D,N)):break
        D=N
    return min(float(x.max()) for x in D),D

def adaptive_rank(pro,F,D,count):
    # Deterministic query-conditioned scheduling; cannot inspect unread views or target IDs.
    score=collections.defaultdict(float)
    for a,b,M,keys in F:
        for i,k in enumerate(keys):
            if k not in count or count[k]>=4 or not len(D[b]):continue
            target=np.minimum(M[i],D[b]); ranked=np.sort(target); top=float(ranked[-1]); second=float(ranked[-2]) if len(ranked)>1 else 0.
            support=float(D[a][i]); uncertainty=1-min(abs(top-.5)*2,1); ambiguity=1-(top-second)
            score[k]=max(score[k],(0.2+support)*(.6*uncertainty+.4*ambiguity)/np.sqrt(count[k]))
    return sorted(score,key=lambda k:(-score[k],k))

def evaluate(pro,rng):
    count=pro.count.copy(); F=pro.factors(count); one,_=soft(pro,F,1); base,D0=soft(pro,F)
    out={'old_hard_exact':pro.exact(pro.factors(count,True)),'neural_1round':one>.5,'neural_soft':base>.5,'neural_exact':pro.exact(F)}
    budget=int(np.ceil(len(count)/2));
    for arm in ['uniform','adaptive','all3']:
        c=count.copy(); F=pro.factors(c); _,D=soft(pro,F)
        if arm=='all3':c={k:3 for k in c};spent=2*len(c)
        else:
            spent=0
            for step in range(2):
                k=(budget+1)//2 if step==0 else budget-spent
                if k<=0:continue
                avail=[x for x in pro.rows if c[x]<4]
                order=adaptive_rank(pro,F,D,c) if arm=='adaptive' else [avail[i] for i in rng.permutation(len(avail))]
                for key in order[:k]:c[key]+=1;spent+=1
                F=pro.factors(c);_,D=soft(pro,F)
            assert spent==budget,(spent,budget)
        F=pro.factors(c); st,_=soft(pro,F);out[arm+'_soft']=st>.5;out[arm+'_exact']=pro.exact(F);out[arm+'_reads']=spent
    out['rows']=len(count);return out

def make_cases(seed):
    rng=random.Random(seed); cases=[]
    for d in [2,4,8]:
        for _ in range(24):
            state=rng.getstate();s,q=fixture(rng,d,'pos');after=rng.getstate();rng.setstate(state);s2,q2=fixture(rng,d,'neg');rng.setstate(after);assert s==s2
            cases.extend([(f'chain_{d}',s,q,True),(f'chain_{d}',s2,q2,False)])
    for _ in range(24):
        for mode in ['pos','neg']:
            s,q=cycle_fixture(rng,mode);cases.append(('cycle',s,q,mode=='pos'))
    for mode in ['pos','neg']:
        n=0
        while n<24:
            z=random_fixture(rng,mode,4)
            if z is not None:s,q=z;cases.append(('random',s,q,mode=='pos'));n+=1
    assert all(independent_oracle(q,s)==y for _,s,q,y in cases);return cases

def main():
    start=time.time();infer,training=train_local(); w,b,_=old_train();print('trained',training,flush=True)
    out={'training':training,'seeds':[20261210,20261211],'noise':[.12,.20,.28],'runs':{}}
    if len(sys.argv)>1 and (P/'results.json').exists():out=json.loads((P/'results.json').read_text())
    for seed in out['seeds']:
        if len(sys.argv)>1 and seed!=int(sys.argv[1]):continue
        cases=make_cases(seed);(P/f'cases_{seed}.json').write_text(json.dumps(cases))
        for sig in out['noise']:
            if len(sys.argv)>2 and sig!=float(sys.argv[2]):continue
            stats=collections.defaultdict(collections.Counter);raw=[]
            for idx,(name,s,q,y) in enumerate(cases):
                obs_seed=seed*100000+idx//2 if name.startswith('chain') else seed*100000+idx
                pro=Problem(q,s,np.random.default_rng(obs_seed),sig,infer,w,b);vals=evaluate(pro,np.random.default_rng(seed+idx));raw.append({'group':name,'label':y,'index':idx,**vals})
                for g in [name,'ALL']:
                    c=stats[g];c['n']+=1
                    for k,v in vals.items():
                        if isinstance(v,(bool,np.bool_)):c[k]+=int(v==y);c[k+'_TP']+=int(v and y);c[k+'_TN']+=int(not v and not y)
                        else:c[k]+=int(v)
            key=f'{seed}_{sig}';out['runs'][key]={k:dict(v) for k,v in stats.items()};(P/f'raw_{key}.json').write_text(json.dumps(raw,default=lambda o:o.item()));(P/'results.json').write_text(json.dumps(out,indent=2));print(key,dict(stats['ALL']),flush=True)
    out['last_invocation_seconds']=time.time()-start;(P/'results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
