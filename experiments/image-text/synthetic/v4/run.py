import random, json, time, collections, itertools
from pathlib import Path
import numpy as np

# Scene nodes: (kind, semantic type, optional anchor), directed labeled role links.
# Query nodes: (kind, semantic type, optional anchor); None anchor is wildcard.
def node(kind,typ,anchor=None): return (kind,typ,anchor)
def compat(q,s): return q[:2]==s[:2] and (q[2] is None or q[2]==s[2])
def init(q,s): return [set(i for i,x in enumerate(s['nodes']) if compat(y,x)) for y in q['nodes']]
def factor_tables(q,s):
    D=init(q,s); edges=set(s['edges'])
    return D,[(a,b,{(i,j) for i in D[a] for j in D[b] if (i,r,j) in edges and (a!=b or i==j)}) for a,r,b in q['edges']]
def static(q,s):
    D,F=factor_tables(q,s)
    return all(D) and all(p for _,_,p in F)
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

def evaluate(cases):
    out={}; methods=['independent','1_round','2_round','4_round','converged','converged_search']
    for name, group in itertools.groupby(cases,key=lambda x:x[0]):
        a=list(group); counts={m:collections.Counter() for m in methods}; rounds=[];visits=[]
        for _,s,q,y in a:
            D,F=factor_tables(q,s); final,r=propagate(D,F); result,v=search(D,F); assert result==y
            rounds.append(r);visits.append(v)
            vals=[all(D) and all(p for _,_,p in F)]+[all(propagate(D,F,k)[0]) for k in [1,2,4]]+[all(final),result]
            for m,p in zip(methods,vals): counts[m]['correct']+=p==y;counts[m]['TP']+=p and y;counts[m]['TN']+=not p and not y
        out[name]={'n':len(a),'positive':sum(z[3] for z in a),'rounds_mean':float(np.mean(rounds)),'rounds_max':max(rounds),'search_visits_mean':float(np.mean(visits)),'methods':{m:dict(c) for m,c in counts.items()}}
    return out

def main():
    rng=random.Random(20261209);cases=[];rejected=0
    for d in [1,2,3,4,6,8]:
        for _ in range(100):
            # Generate paired query and scene by resetting rng (same scene and same shuffle).
            state=rng.getstate();s,q=fixture(rng,d,'pos');after=rng.getstate();rng.setstate(state);s2,q2=fixture(rng,d,'neg');rng.setstate(after);assert s==s2
            cases.extend([(f'chain_{d}',s,q,True),(f'chain_{d}',s2,q2,False)])
    for _ in range(100):
        for mode in ['pos','neg']:
            s,q=cycle_fixture(rng,mode);cases.append(('cycle',s,q,mode=='pos'))
    # random positives/negatives: separate scenes; negatives must be oracle-incompatible, all attempts counted.
    for _ in range(200):
        s,q=random_fixture(rng,'pos',4);cases.append(('random',s,q,True))
    n=0
    while n<200:
        z=random_fixture(rng,'neg',4)
        if z is None:rejected+=1;continue
        s,q=z;cases.append(('random',s,q,False));n+=1
    start=time.time(); results=evaluate(cases)
    payload={'seed':20261209,'random_negative_rejected':rejected,'evaluation_seconds':time.time()-start,'results':results}
    p=Path(__file__).parent;(p/'results.json').write_text(json.dumps(payload,indent=2));(p/'cases.json').write_text(json.dumps(cases)); print(json.dumps(payload,indent=2))
if __name__=='__main__':main()
