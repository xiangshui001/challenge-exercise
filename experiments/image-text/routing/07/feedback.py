"""Counterfactual analysis of the stopping gate. Actual box scores are never shuffled."""
from run import *

def shuffle_gate(sig,post,clf,trials=2000):
    rng=np.random.default_rng(86401)
    f=sig['first'];n=len(f)
    z=np.clip((post['observed']-clf.mu)/clf.sd,-5,5)
    base=z[:,:-7] @ clf.beta[:-8]+clf.beta[-1]
    update=z[:,-7:] @ clf.beta[-8:-1]
    permutations=np.tile(np.arange(n),(trials+1,1))
    for role in (1,2):
        keep=np.flatnonzero(f==role)
        permutations[1:,keep]=np.stack([rng.permutation(keep) for _ in range(trials)])
    v=net(softmax(base[None,:,:]+update[permutations],axis=-1))
    assert np.allclose(v[0],net(post['post']))
    actions={'stop025':v>.025}
    for k in [160,int(actions['stop025'][0].sum())]:
        actions['k'+str(k)]=np.stack([rankpick(row,k,sig['ties']) for row in v])
    return actions

def main():
    rs=rows('test');n=len(rs);idx=np.arange(n)
    w,gw,ms,_=train()
    sig,post,plans,online,seq,split=decide(rs,w,gw,ms)
    f=sig['first']
    gates=shuffle_gate(sig,post,ms['post'])
    assert np.array_equal(gates['stop025'][0],split[.025,'post']==3)
    assert np.array_equal(gates['k160'][0],seq['post']==3)
    check=outcomes(rs,w,gw,f)
    gd=labels('test',rs)
    ys=np.array([[s.choice in g for s in state] for state,g in zip(check,gd)])
    y0=ys[:,0];y1=ys[idx,f];y2=ys[:,3];rev=ys[idx,3-f]
    result=[]
    for gate,t in gates.items():
        totals=np.where(t,y2,y1).sum(1)
        result.append(dict(rule=gate,kept=t[0].sum(),correct=totals[0],trials=len(t)-1,
           shuffle_kept=rnd(t[1:].sum(1).mean()),changed=rnd((t[1:]!=t[0]).sum(1).mean()),
           shuffle_correct=rnd(totals[1:].mean()),q025=rnd(np.quantile(totals[1:],.025)),
           q975=rnd(np.quantile(totals[1:],.975)),at_least_real=rnd((totals[1:]>=totals[0]).mean()),
           shuffle_fix=rnd((t[1:]&y2&~y1).sum(1).mean()),shuffle_harm=rnd((t[1:]&~y2&y1).sum(1).mean())))
    save('shuffle',result)
    t=split[.025,'post'];cc=ys[idx,t]
    pre=split[.025,'match_pre']
    log=[]
    for label,ref in [('all',y2),('first',y1),('pre_same_n',ys[idx,pre]),('pre_same_cost',ys[idx,split[.025,'pre']])]:
        log.append(dict(reference_policy=label,**compare(cc,ref),**interval(cc,ref)))
    save('paired_stop',log)
    details=[]
    for i in np.flatnonzero(y1!=y2):
        r=rs[i];ids=local_ids(r)
        if y1[i]:kind='damage'
        elif rev[i]:kind='reverse_first_suffices'
        elif any(s in ids[0] and o in ids[1] for s,o in gd[i]):kind='old_cross'
        elif all(s not in ids[0] and o not in ids[1] for s,o in gd[i]):kind='both_new'
        else:kind='other'
        details.append(dict(key=r['key'],event=kind,initial=int(y0[i]),first=int(y1[i]),reverse=int(rev[i]),both=int(y2[i]),
           pre_est=rnd(net(sig['pre'][i,f[i]-1])),post_est=rnd(net(post['post'][i])),pre_match=int(pre[i]==3),
           pre025=int(split[.025,'pre'][i]==3),post025=int(t[i]==3),change_vs_first=int(cc[i])-int(y1[i]),
           first_box=pair(check[i][f[i]].choice),both_box=pair(check[i][3].choice),
           both_in_single_pool=int(any(check[i][j].covers(gd[i]) for j in (1,2)))))
    save('second_events',details)
    print('Second step events',Counter(d['event'] for d in details))
    counts=[]
    for name,subset in [('stop_or_both',[y0,y2]),('fixed_first_or_both',[y1,y2]),('skip_first_or_both',[y0,y1,y2]),
                        ('all_actions',ys.T),('any_pair',[np.array([z[3].covers(g) for z,g in zip(check,gd)])])]:
        counts.append(dict(oracle=name,correct=np.any(subset,axis=0).sum()))
    save('ceilings',counts)
    print('Paired stopping, feedback, upper bounds saved.')
if __name__=='__main__':main()
