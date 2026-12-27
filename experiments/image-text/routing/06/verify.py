"""Access-controlled replays and accounting tests. Test labels are not used for any route."""
from run import *
from diagnostics import bounded,permitted,key,allocate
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
    rs,opts,old,new,risk,plans,side,signals=calculate()
    w,gw,models=fit_models()
    blinded=[dict(r,cols=None) for r in rs]
    masked=[restricted(r) for r in rs]
    a=evaluate_signals(blinded,gw,models,False);b=evaluate_signals(masked,gw,models,True)
    for k in a:assert np.allclose(a[k],old[k]) and np.allclose(b[k],new[k])
    r2,p2,s2=level1(masked,a,b)
    for k in p2:assert np.array_equal(p2[k],plans[k])
    assert np.array_equal(s2,side)
    for r in masked:
        assert [col.seen for col in r['cols']]==local_ids(r)
    # Sequential policies see one column only until the second batch has been chosen.
    observed=[]
    for q,m,ss in zip(rs,side,opts):
        v=score(*view(restricted(q,m),m),m,w,gw)
        assert same_as(v,ss[m]);observed.append(v)
    for u in [False,True]:
        result=second(masked,gw,models,side,observed,u)
        for method,t in result.items():
            name=('post_' if u else 'pre_')+method
            assert np.allclose(t,signals[name])
            p2[480,name]=np.where(take(t,160,tie_order(rs)),3,s2)
    replay=0
    for (k,name),actions in p2.items():
        if k not in (160,480):continue
        assert sum(int(m>0)+int(m==3) for m in actions)==k
        for i,(r,m) in enumerate(zip(rs,actions)):
            v=score(*view(restricted(r,m),m),m,w,gw)
            assert same_as(v,opts[i][m]);replay+=1
    print('No hidden reads in policy inputs;',replay,'restricted decision replays passed.')
    order=np.lexsort((tie_order(rs),-risk['after']))
    for pol in ('after','risk_both'):
        log=[r for r in table('equal_cost_log') if r['policy']==pol]
        budgets=allocate(386,np.array([int(r['available']) for r in log]),order)
        assert np.array_equal(budgets,[int(r['allocated']) for r in log])
        for i,(r,m,allow,t) in enumerate(zip(rs,plans[160,pol],budgets,log)):
            q,cols=view(restricted(r,m),m)
            extra=sorted(permitted(q,cols,m),key=lambda pair:key(pair,q,cols))
            selected,trial,_=bounded(q,cols,extra[:allow],w,gw)
            assert len(trial)-len(set(displayed(q)))==allow
            assert pair(selected)==t['guess']
    print('Both 160-read policies used exactly 386 extra pair scores in the capped replay.')
    gold=labels('test',rs)
    correct=np.array([[s.choice in g for s in ss] for ss,g in zip(opts,gold)])
    cov=np.array([[s.covers(g) for s in ss] for ss,g in zip(opts,gold)])
    for i,ss in enumerate(opts):
        init=set(displayed(rs[i]));pools=[set(s.pool) for s in ss]
        assert pools[0]==init and pools[1]&pools[2]==init and pools[1]|pools[2]<=pools[3]
        for j in [0,1]:
            for z in pools[1+j]-init:
                assert z[j] not in local_ids(rs[i])[j] and z[1-j] in local_ids(rs[i])[1-j]
    for line in table('budgets'):
        ix=plans[int(line['budget']),line['policy']]
        cc=correct[np.arange(len(rs)),ix];hit=cov[np.arange(len(rs)),ix]
        assert int(line['total'])==cc.sum()==correct[:,0].sum()+int(line['fix'])-int(line['harm'])
        assert int(line['new_coverage'])==int(hit.sum()-cov[:,0].sum())
    eq_logs=[r for r in table('equal_cost_log') if r['policy']=='after']
    tw_logs=[r for r in table('equal_cost_log') if r['policy']=='risk_both']
    comp=paired(np.array([bool(int(r['ok'])) for r in tw_logs]),np.array([bool(int(r['ok'])) for r in eq_logs]))
    print('Score and pool accounting passed. Capped two versus one:',comp)
if __name__=='__main__':main()
