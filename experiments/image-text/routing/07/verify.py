"""Audits of masked information, decisions and table accounting."""
from controls import *
class HiddenColumn:
    def __init__(self,seq,allowed):
        self.seq=seq
        self.allowed=set(allowed)
        self.seen=set()
    def __getitem__(self,i):
        assert i in self.allowed,(i,self.allowed)
        self.seen.add(i)
        return self.seq[i]
    def __iter__(self):
        for i in range(len(self.seq)):yield self[i]
def restricted(r,action=0):
    return dict(r,cols=[HiddenColumn(col,range(len(col)) if action&(j+1) else local_ids(r)[j]) for j,col in enumerate(r['cols'])])
def same_as(v,state):
    return v.pool==state.pool and v.choice==state.choice and np.allclose(v.extra,state.extra)
def main():
    rs=rows('test');n=len(rs);idx=np.arange(n)
    w,gw,ms,_=train()
    a,b,plans,online,seq,split=decide(rs,w,gw,ms)
    side=a['first']
    masked=[restricted(r) for r in rs]
    a2=before(masked,gw,ms)
    for k,v in a.items():assert np.allclose(v,a2[k]),k
    for r in masked:assert [col.seen for col in r['cols']]==local_ids(r)
    r1=[restricted(q,j) for q,j in zip(rs,side)]
    first=[open_first(q,j,w,gw) for q,j in zip(r1,side)]
    b2=after(masked,gw,ms,side,first)
    for k,v in b.items():assert np.allclose(v,b2[k]),k
    for cost in COSTS:
        plan=initial_plan(a2,cost)
        assert np.array_equal(plan,online[cost,'plan'])
        inp=[restricted(q,m) for q,m in zip(rs,online[cost,'start'])]
        actual,confidence=sequential_start(inp,w,gw,ms,plan,side)
        assert np.array_equal(actual,online[cost,'start'])
        assert np.array_equal(np.where((actual>0)&(net(confidence)>cost),3,actual),online[cost,'revise'])
        assert np.array_equal(np.where(net(b2['post'])>cost,3,side),split[cost,'post'])
    opts=outcomes(rs,w,gw,side)
    for row,o,s in zip(opts,first,side):assert same_as(o,row[s])
    for i,r in enumerate(rs):
        for j,state in enumerate(opts[i]):
            v=score(*view(restricted(r,j),j),j,w,gw)
            assert same_as(v,state)
            if j in (1,2):
                assert set(opts[i][0].pool)<=set(v.pool)<=set(opts[i][3].pool)
    print('Masked pre- and post-gate checks passed. Replayed',n*4,'authorized scores.')
    gold=labels('test',rs)
    ys=np.array([[s.choice in g for s in state] for state,g in zip(opts,gold)])
    sizes=np.array([[len(s.pool) for s in state] for state in opts])
    for fs in ('fixed_budget','stopping','second_budget','second_stop'):
        for row in table(fs):
            name=row['policy'];c=float(row.get('cost',0))
            if fs=='fixed_budget':act=plans[name,int(row['k'])]
            elif fs=='stopping':act=online[c,name]
            elif fs=='second_budget':act=seq[name]
            else:act=split[c,name]
            expected=measure(act,ys,sizes,c,side if fs.startswith('second') else None)
            for k,v in expected.items():assert np.isclose(float(row[k]),float(v)),(fs,name,c,k)
    for i,r in enumerate(table('cases')):
        assert r['key']==rs[i]['key']
        assert all(pair(s.choice)==r[m] for s,m in zip(opts[i],MODES))
        assert r['trace']==''.join(str(int(ys[i,j])) for j in (0,side[i],3))
    logs=table('cap_cases')
    for line in table('cap_results'):
        group=line['group'];pol=line['policy']
        records=[r for r in logs if r['group']==group and r['policy']==pol]
        assert len(records)==n
        fresh=0;correct=0
        for i,(r,l) in enumerate(zip(rs,records)):
            m=MODES.index(l['action'])
            q,cols=view(restricted(r,m),m)
            keep=set(opts[i][side[i] if group.startswith('second') else 0].pool)
            options=sorted(permitted(q,cols,m)-keep,key=lambda v:key(v,q,cols))
            assert len(options)==int(l['available'])
            j=int(l['quota']);assert 0<=j<=len(options)
            z,pool,_=bounded(q,cols,keep|set(options[:j]),w,gw)
            assert pair(z)==l['guess'] and (z in gold[i])==int(l['ok'])
            correct+=int(z in gold[i]);fresh+=len(pool)-sizes[i,0]
        assert fresh==int(line['capped']) and correct==int(line['score'])
    for i,r in enumerate(table('local_cross')):
        q=score(*view(masked[i],0),3,w,gw)
        assert pair(q.choice)==r['guess'] and int(r['local_ok'])==int(q.choice in gold[i])
    assert sum(int(l['count']) for l in table('paths'))==n
    assert len(table('second_events'))==int((ys[idx,side]!=ys[:,3]).sum())
    assert sum(ys[idx,split[.025,'post']])==124
    print('Counts, trajectories, local recombination and all six capped schedules verified.')
if __name__=='__main__':main()
