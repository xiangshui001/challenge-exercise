"""Enforce temporal access order and recompute scores by direct coefficient masks."""
import engine as en
from engine import *
import revise
from stability import RULES
class Barrier:
    def __init__(self,r,w,trace):
        self.w=w;self.trace=trace;self.calls=[];self.open=set();self.permitted=set(range(12,18))
        self.anchors=local_ids(r)
        self.seen=[set(),set()]
        self.row=dict(r,cols=[Ranks(self,z,j) for j,z in enumerate(r['cols'])])
    def __getitem__(self,k):
        if isinstance(k,slice):
            keys=range(*k.indices(len(self.w)))
        else:keys=[k]
        assert set(keys)<=self.permitted
        return self.w[k]
class Ranks:
    def __init__(self,g,z,j):self.g=g;self.z=z;self.j=j
    def __getitem__(self,t):
        assert self.j in self.g.open or t in self.g.anchors[self.j]
        self.g.seen[self.j].add(t)
        return self.z[t]
    def __iter__(self):
        assert self.j in self.g.open
        for k in range(len(self.z)):yield self[k]
orig=en.activate
def guarded(q,w,j,src):
    assert isinstance(w,Barrier)
    if j in w.open:assert len(w.open)==1 and w.calls[-1][1]!=src
    else:
        assert len(w.open)<2
        if w.open:assert w.seen[1-j]==set(range(len(q['boxes'])))
        assert w.seen[j]==w.anchors[j]
    w.calls.append((j,src))
    if w.trace is not None:assert w.trace[-1]=='pick'+ROLE[j]+SRC[src]
    start=6*src
    w.permitted={start+2*j,start+2*j+1,start+4,start+5}
    res=orig(q,w,j,src)
    w.open.add(j);w.permitted=set(range(12,18))
    return res
def independent(r,w,gw):
    q,col=view(r,3)
    pool=score(q,col,3,w,gw).pool
    s,o=np.array(pool).T
    a,b=displayed(q)
    code=(s==a[0]).astype(int)+2*(o==a[1])+4*(s==b[0])+8*(o==b[1])
    code+=np.array([16*col[0][i]+96*col[1][k] for i,k in pool])
    design=E.design(q,{'R':q['R']},code)
    geom=G.geom(q['boxes'],s,o)@gw
    winners={};matrix={}
    for route in PATHS:
        for rule in RULES:
            coef=w.copy();coef[:12]=0
            for j,k in enumerate(route):
                off=6*SRC.index(k)
                part=slice(off+2*j,off+2*j+2)
                coef[part]=w[part]
                mixed=route[0]!=route[1]
                drop=(rule=='all' or rule=='mixed' and mixed or rule=='same' and not mixed or
                   rule=='mixed_'+k and mixed or rule=='conflict' and mixed and a[1-j]!=b[1-j])
                if not drop:coef[off+4:off+6]+=.5*w[off+4:off+6]
            z=design@coef+geom
            winner=min(range(len(pool)),key=lambda t:(-z[t],tuple(q['boxes'][s[t]]),tuple(q['boxes'][o[t]]),t))
            winners[route,rule]=pair(pool[winner])
            if rule in ['original','mixed']:matrix[route,rule]=dict(zip([pair(t) for t in pool],z))
    return winners,matrix

def main():
    w,gw,dev,gd,raw=prep();rs=rows('test');byid={r['key']:i for i,r in enumerate(rs)}
    m=fit_models(*oof(dev,gd,raw,gw,0))
    en.activate=guarded;revise.activate=guarded
    try:
        for row in table('live'):
            r=rs[byid[row['key']]];j=ROLE.index(row['first']);trace=[]
            guard=Barrier(r,w,trace)
            k,d,z=play(guard.row,guard,gw,m,j,row['method'],trace)
            assert PATHS[k]==row['route'] and pair(z)==row['final'] and pair(d)==row['intermediate']
            assert ' '.join(trace)==row['trace']
            assert guard.calls==[(h,SRC.index(row['route'][h])) for h in [j,1-j]]
            assert all(x==set(range(len(r['boxes']))) for x in guard.seen)
        for rec in table('revision_cases'):
            r=rs[byid[rec['key']]];j=ROLE.index(rec['first'])
            for flag in [False,True]:
                guard=Barrier(r,w,None);k,ans,c=revise.play_revised(guard.row,guard,gw,m,j,flag)
                assert PATHS[k]==rec['revise_feedback' if flag else 'revise_evidence']
                if flag:assert pair(ans)==rec['after']
                assert len(guard.calls)==2+c
    finally:en.activate=orig;revise.activate=orig
    print('5,120 live replays passed temporal and parameter access checks.')
    output=[independent(r,w,gw) for r in rs]
    for r,(wins,_) in zip(table('cases'),output):
        for path in PATHS:assert wins[path,'original']==r[path]
    for rec in table('joint_cases'):
        wins=output[byid[rec['key']]][0]
        for rule in RULES:assert wins[rec['route'],rule]==rec[rule]
    for rec in table('candidate_terms'):
        mat=output[byid[rec['key']]][1]
        for k,q in [('original','original'),('mixed','removed')]:
            assert abs(mat[rec['route'],k][rec['candidate']]-float(rec[q]))<1.e-6
    print('All 8,580 candidate decompositions passed direct coefficient checks.')
    gold=labels('test',rs);labels0=[set(map(pair,y)) for y in gold]
    for j in ROLE:
        schedules=[r for r in table('schedule') if r['first']==j]
        for name,rule in [('results','original'),('all_off_results','all')]:
            for rec in table(name):
                if rec['first']!=j or rec['split']!='0':continue
                method=rec['method']
                paths=[row.get(method,method) for row in schedules]
                actual=[winners[p,rule] in g for (winners,_),p,g in zip(output,paths,labels0)]
                assert int(rec['right'])==sum(actual)
        for rec in table('joint_folds'):
            if rec['first']!=j or rec['split']!='0':continue
            actual=[winners[h['feedback'],rec['rule']] in g for (winners,_),h,g in zip(output,schedules,labels0)]
            assert sum(actual)==int(rec['right'])
    print('Primary scores, intervention totals, both directions and all-off final scoring independently checked.')
if __name__=='__main__':main()
