"""Restricted replay and independent coefficient-level validation."""
from experiment import *
import engine as en
import retention as re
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
    assert len(w.calls)<=2
    start=6*src
    w.permitted={start+2*j,start+2*j+1,start+4,start+5}
    res=orig(q,w,j,src)
    w.open.add(j);w.permitted=set(range(12,18))
    return res
def independent(r,w,gw,j,route):
    q,col=view(r,3);pool=score(q,col,3,w,gw).pool
    s,o=np.array(pool).T;a,b=displayed(q)
    code=(s==a[0]).astype(int)+2*(o==a[1])+4*(s==b[0])+8*(o==b[1])
    code+=np.array([16*col[0][i]+96*col[1][k] for i,k in pool])
    x=E.design(q,{'R':q['R']},code);g=G.geom(q['boxes'],s,o)@gw
    outputs={}
    for key,(u,v,m) in ACTIONS.items():
        coef=w.copy();coef[:12]=0
        for index,t in enumerate(route):
            offset=6*SRC.index(t)
            block=slice(offset+2*index,offset+2*index+2)
            coef[block]=w[block]*(m if index==j else 1.)
            coef[offset+4:offset+6]+=.5*(u if index==j else v)*w[offset+4:offset+6]
        z=x@coef+g
        k=min(range(len(pool)),key=lambda d:(-z[d],tuple(q['boxes'][s[d]]),tuple(q['boxes'][o[d]]),d))
        outputs[key]=pair(pool[k])
    return outputs

class GateGuard:
    def __init__(self,d,guard,phase):
        self.d=d;self.guard=guard;self.phase=phase
    def __call__(self,x):
        if self.phase=='pre':
            assert len(self.guard.calls)==2
            rear=self.guard.calls[1][0]
            assert self.guard.seen[rear]==self.guard.anchors[rear]
        else:
            assert all(v==set(range(len(self.guard.row['boxes']))) for v in self.guard.seen)
        return self.d(x)
def main():
    w,gw,dev,gd,raw=prep()
    rs=rows('test');gold=labels('test',rs)
    records=table('cases');choices=table('decisions')
    assert len(records)==640 and len(choices)==3200
    router,ex=training(dev,gd,raw,gw,0)
    gates=[gate_fit(dev,gd,ex,j,0)[0] for j in (0,1)]
    re.activate=guarded
    try:
        for row,log in zip(records,choices[:640]):
            j=ROLE.index(row['first']);i=int(row['key'].split('-')[1]);r=rs[i]
            assert r['key']==log['key'] and log['first']==row['first']
            for zero in (False,True):
                trace=[];guard=Barrier(r,w,None)
                controlled={k:(GateGuard(learner,guard,k) if k!='constant' else learner) for k,learner in gates[j].items()}
                state,act,probs=inference(guard.row,guard,gw,router,controlled,j,zero,trace=trace)
                assert trace==['first_expert','first_read','second_expert','predict_early','second_read','predict_after','compute_options','review']
                assert len(guard.calls)==2 and guard.calls[0][0]==j and guard.calls[1][0]==1-j
                if zero:
                    assert pair(state.answers['clear'])==log['alt_clear'] and PATHS[state.route]==log['alt_route']
                    continue
                assert (PATHS[state.route],pair(state.cur))==(row['route'],row['temp'])
                estimates=independent(r,w,gw,j,row['route'])
                for name,a in estimates.items():
                    assert a==row[name]==pair(state.answers[name]),(name,a,row[name])
                for name,a in act.items():
                    assert a==log[name] and estimates[a]==row[name]
                for name,p in answers((state,act,probs)).items():
                    assert int(row['ok_'+name])==int(p in gold[i])
    finally:re.activate=orig
    print('Passed 1,280 time-restricted replays and 5,760 direct scoring checks.')
    for j in ROLE:
        primary=[v for v in records if v['first']==j]
        for v in table('results'):
            if v['split']!='0' or v['first']!=j:continue
            ok=np.array([bool(int(c['ok_'+v['method']])) for c in primary])
            ref=np.array([bool(int(c['ok_clear'])) for c in primary])
            for name,value in compare(ok,ref).items():assert np.isclose(float(v[name]),value)
        sub=[a for a in table('second_decisions') if a['first']==j]
        for a,b in zip(primary,sub):
            assert a['key']==b['key']
            assert b['outcome_'+b['feedback']]==a['forget_first']
        for r in table('second_scores'):
            if r['split']!='0' or r['first']!=j:continue
            assert int(r['right'])==sum(v['outcome_'+v[r['method']]] in set(a['gold'].split('|')) for a,v in zip(primary,sub))
        for r in table('shift_results'):
            if r['first']!=j or r['method']!='normal':continue
            method='keep' if r['terminal']=='both' else 'forget_first'
            original=next(z for z in table('results') if z['method']==method and z['first']==j and z['split']==r['split'])
            assert r['right']==original['right']
    print('Route audits, first-stage intervention baselines and exact-match accounting checked.')
if __name__=='__main__':main()
