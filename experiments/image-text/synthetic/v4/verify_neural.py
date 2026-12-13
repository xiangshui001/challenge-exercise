from pathlib import Path
import json,time,collections, itertools
import numpy as np
import torch
from run import factor_tables,propagate,search,init
P=Path(__file__).parent

def independent_oracle(q,s):
    # Independent backtracking, no arc consistency or factor tables.
    D=init(q,s); E=set(tuple(e) for e in s['edges']); Q=q['edges']; assigned={}
    order=sorted(range(len(D)),key=lambda i:(len(D[i]),-sum(a==i or b==i for a,r,b in Q)))
    def dfs(k):
        if k==len(order):return True
        i=order[k]
        for v in D[i]:
            assigned[i]=v
            if all((assigned[a],r,assigned[b]) in E for a,r,b in Q if a in assigned and b in assigned) and dfs(k+1):return True
        assigned.pop(i,None);return False
    return dfs(0)

def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def train():
    rng=np.random.default_rng(38932); n=40000; d=32
    target=normalize(rng.normal(size=(n,d))); other=normalize(rng.normal(size=(n,d))); y=rng.integers(0,2,size=n)
    ptr=normalize(target+rng.normal(0,.12,size=(n,d))); candidate=np.where(y[:,None],target,other)
    cosine=(ptr*candidate).sum(1).astype('float32')
    torch.manual_seed(42); torch.set_num_threads(1)
    model=torch.nn.Linear(1,1); opt=torch.optim.Adam(model.parameters(),lr=.08)
    X=torch.from_numpy(cosine[:,None]); Y=torch.from_numpy(y.astype('float32')[:,None]);
    for _ in range(350):
        opt.zero_grad(); loss=torch.nn.functional.binary_cross_entropy_with_logits(model(X),Y);loss.backward();opt.step()
    w=float(model.weight.detach().item());b=float(model.bias.detach().item());return w,b,float(loss.item())

def neural_factors(q,s,rng,sigma,w,b):
    # Given candidate source and role, read an observed continuous pointer; infer target from match.
    # Unary type/anchor evidence and role availability remain oracle. No true target indices exposed to solver.
    D=init(q,s); n=len(s['nodes']); V=normalize(rng.normal(size=(n,32))); ptr={}; actual={}
    for i,r,j in s['edges']:
        ptr[i,r]=normalize(V[j]+rng.normal(0,sigma,size=32));actual[i,r]=j
    F=[];cnt=collections.Counter()
    for a,r,c in q['edges']:
        allowed=set()
        for i in D[a]:
            if (i,r) not in ptr:continue
            for j in D[c]:
                p=w*float(ptr[i,r]@V[j])+b>0;y=actual[i,r]==j
                cnt['TP']+=p and y;cnt['TN']+=not p and not y;cnt['FP']+=p and not y;cnt['FN']+=not p and y
                if p and (a!=c or i==j):allowed.add((i,j))
        F.append((a,c,allowed))
    return D,F,cnt

def main():
    cases=json.loads((P/'cases.json').read_text()); start=time.time(); checked=sum(independent_oracle(q,s)==y for _,s,q,y in cases); assert checked==len(cases)
    w,b,loss=train(); out={'independent_oracle_verified':checked,'train':{'examples':40000,'dimension':32,'sigma':.12,'weight':w,'bias':b,'threshold':-b/w,'loss':loss},'test':{}}
    for sigma in [.06,.12,.20]:
        rng=np.random.default_rng(79982); result={}
        for name,grp in itertools.groupby(cases,key=lambda x:x[0]):
            c=collections.Counter(); local=collections.Counter(); n=0
            for _,s,q,y in grp:
                D,F,cnt=neural_factors(q,s,rng,sigma,w,b);local.update(cnt);n+=1
                vals={'independent':all(D) and all(p for _,_,p in F),'1_round':all(propagate(D,F,1)[0]),'converged':all(propagate(D,F)[0]),'converged_search':search(D,F)[0]}
                for k,p in vals.items():c[k]+=p==y;c[k+'_TP']+=p and y;c[k+'_TN']+=not p and not y
            result[name]={'n':n,'methods':dict(c),'local':dict(local)}
        out['test'][str(sigma)]=result
    out['seconds']=time.time()-start;(P/'neural_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
