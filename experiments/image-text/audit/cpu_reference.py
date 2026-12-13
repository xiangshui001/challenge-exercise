"""Selected NumPy-only CPU-V4 definitions, copied from the project, with imports consolidated.
No neural training or model inference. See README.md for provenance.
"""
import itertools, random, collections
import numpy as np


def node(kind,typ,anchor=None): return (kind,typ,anchor)


def compat(q,s): return q[:2]==s[:2] and (q[2] is None or q[2]==s[2])


def init(q,s): return [set(i for i,x in enumerate(s['nodes']) if compat(y,x)) for y in q['nodes']]


def factor_tables(q,s):
    D=init(q,s); edges=set(s['edges'])
    return D,[(a,b,{(i,j) for i in D[a] for j in D[b] if (i,r,j) in edges and (a!=b or i==j)}) for a,r,b in q['edges']]


def propagate(D,F,steps=None):
    D=[set(x) for x in D]; rounds=0
    while steps is None or rounds<steps:
        N=[set(x) for x in D]
        for a,b,p in F:
            p2=[(i,j) for i,j in p if i in D[a] and j in D[b]]
            N[a].intersection_update(i for i,j in p2); N[b].intersection_update(j for i,j in p2)
        rounds+=1
        if not all(N): return N,rounds
        if N==D: return N,rounds
        D=N
    return D,rounds


def search(D,F):
    D,r=propagate(D,F); visits=1
    if not all(D): return False,visits
    if all(len(x)==1 for x in D): return True,visits
    k=min((i for i in range(len(D)) if len(D[i])>1),key=lambda i:len(D[i]))
    for v in sorted(D[k]):
        d=[set(x) for x in D]; d[k]={v}
        ok,n=search(d,F); visits+=n
        if ok:return True,visits
    return False,visits


def exact(q,s): return search(*factor_tables(q,s))[0]


def fixture(rng,depth,mode):
    # 2 disjoint parallel branches with random distractor identities and shuffled node ids.
    # Anchors A/B and X/Y each have same semantic type, but distinct identifying features.
    S={'nodes':[],'edges':[]}; Q={'nodes':[],'edges':[]}
    def add(g,x): g['nodes'].append(x);return len(g['nodes'])-1
    def link(g,i,r,j):g['edges'].append((i,r,j))
    stypes=[rng.choice(['push','give','hold','near']) for _ in range(depth)]
    # random role names, from a fixed vocabulary, and arity 2..4
    roles=['agent','object','recipient','context']; arity=[rng.randint(2,4) for _ in range(depth)]
    for lane in range(2):
        start=add(S,node('E','person',['A','B'][lane]));end=add(S,node('E','object',['X','Y'][lane])); prev=start
        for k in range(depth):
            s=add(S,node('S',stypes[k]));link(S,s,'source',prev)
            if k==depth-1: link(S,s,'target',end)
            else: link(S,s,'target',add(S,node('E','object')))
            for r in roles[:arity[k]-2]:link(S,s,r,add(S,node('E','other')))
            prev=s
    # Build two query branches (same bag of nodes/relations for positive & negative).
    # Only target anchors swapped in negative; node type and per-role local evidence unchanged.
    for lane in range(2):
        start=add(Q,node('E','person',['A','B'][lane]));end=add(Q,node('E','object',['X','Y'][lane if mode=='pos' else 1-lane]));prev=start
        for k in range(depth):
            s=add(Q,node('S',stypes[k]));link(Q,s,'source',prev)
            link(Q,s,'target',end if k==depth-1 else add(Q,node('E','object')))
            for r in roles[:arity[k]-2]:link(Q,s,r,add(Q,node('E','other')))
            prev=s
    return shuffle(S,rng),shuffle(Q,rng)


def shuffle(g,rng):
    p=list(range(len(g['nodes'])));rng.shuffle(p); inv={i:j for j,i in enumerate(p)}
    return {'nodes':[g['nodes'][i] for i in p],'edges':[(inv[a],r,inv[b]) for a,r,b in g['edges']]}


def cycle_fixture(rng,mode):
    # Three structure nodes each bind two entities; query requires triangle. Negative scene is 6-cycle.
    # All unary and local edge constraints identical in type; no distinctness assumed.
    S={'nodes':[], 'edges':[]};Q={'nodes':[], 'edges':[]}
    def make(g,n,offset):
        g['nodes']=[node('E','person')]*n+[node('S','link')]*n
        g['edges']=[(n+i,'source',i) for i in range(n)]+[(n+i,'target',(i+offset)%n) for i in range(n)]
    make(S,6,2 if mode=='pos' else 1);make(Q,3,1)
    return shuffle(S,rng),shuffle(Q,rng)


def random_fixture(rng,mode,depth):
    # Random scene DAG, query samples a chain of existing structures and their roles.
    # Negative rewires two role links while preserving types and role inventory; verify by exact oracle.
    S={'nodes':[node('E',rng.choice(['person','object'])) for _ in range(8)],'edges':[]}
    # add one identity anchor per entity, query uses a random subset
    S['nodes']=[(a,b,str(i)) for i,(a,b,_) in enumerate(S['nodes'])]
    for i in range(12):
        n=len(S['nodes']); S['nodes'].append(node('S',rng.choice(['push','give','hold','near'])))
        for r in ['source','target','context'][:rng.randint(2,3)]:
            S['edges'].append((n,r,rng.randrange(n)))
    # select a connected subgraph with structures as parent, possibly shared targets
    by=collections.defaultdict(list)
    for a,r,b in S['edges']:by[a].append((a,r,b))
    chosen={rng.randrange(8,20)}; edges=[]; frontier=list(chosen)
    for _ in range(depth):
        if not frontier: break
        a=frontier.pop(0)
        for edge in by[a]:
            edges.append(edge); b=edge[2]
            if b not in chosen:
                chosen.add(b)
                if b in by:frontier.append(b)
    ids=sorted(chosen); mp={v:i for i,v in enumerate(ids)}
    Q={'nodes':[(a,b,c if a=='E' and rng.random()<.65 else None) for a,b,c in [S['nodes'][i] for i in ids]],'edges':[(mp[a],r,mp[b]) for a,r,b in edges]}
    if mode=='neg':
        # swap targets of two factors of same target type, preserving role inventory.
        options=[]
        for i,j in itertools.combinations(range(len(Q['edges'])),2):
            a,r,b=Q['edges'][i];c,t,d=Q['edges'][j]
            if b!=d and Q['nodes'][b][:2]==Q['nodes'][d][:2]:options.append((i,j))
        rng.shuffle(options)
        for i,j in options:
            a,r,b=Q['edges'][i];c,t,d=Q['edges'][j]
            alt={'nodes':Q['nodes'],'edges':Q['edges'].copy()};alt['edges'][i]=(a,r,d);alt['edges'][j]=(c,t,b)
            if not exact(alt,S):return shuffle(S,rng),shuffle(alt,rng)
        return None
    return shuffle(S,rng),shuffle(Q,rng)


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
