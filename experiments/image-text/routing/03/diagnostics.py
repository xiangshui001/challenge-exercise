"""Exploratory decoder sensitivity. No new GPU features. Refit gates on development only."""
from experts import *
from run import save,eq,score
from inspect_paths import table
GRID=(1.,.75,.5,.25,0.)
def do():
    tr=data('dev');tg=labels('dev',tr);ev=data('test')
    blocks_dev=[list(blocks(r,g)) for r,g in zip(tr,tg)]
    baseline=table('summary.csv')
    priors=table('anchoring.csv')
    replay=table('anchoring_replay.csv')
    traces=table('traces.csv')
    assert len(replay)==320*len(GRID)
    def test_outputs(alpha):
        part=[p for p in replay if float(p['alpha'])==alpha]
        assert [p['key'] for p in part]==[r['key'] for r in ev]
        return np.stack([np.array([[int(z) for z in p[a].split('-')] for p in part]) for a in PAIRS],axis=1)
    x=np.vstack([init_features(base(r)) for r in tr])
    xe=np.vstack([init_features(base(r)) for r in ev])
    extra=lambda rows,a:np.vstack([feedback(base(r),a,r[a]) for r in rows])
    ux={a:extra(tr,a) for a in ROLES}
    ex={a:extra(ev,a) for a in ROLES}
    statistics=[];summary=[];counters=[]
    for rep in range(5):
        fold=fold_for(tr,rep)
        truth=np.zeros((len(GRID),len(tr),3),dtype=int)
        for f in range(5):
            idx=np.where(fold!=f)[0]
            w=fit_decoder(blocks_dev,idx)
            for k,alpha in enumerate(GRID):
                u=w.copy();u[:6]*=alpha
                for j in np.where(fold==f)[0]:
                    b=base(tr[j])
                    for p,pair in enumerate(PAIRS):
                        z=decode(b,{a:tr[j][a] for a in pair},u if 'R' in pair else w)
                        truth[k,j,p]=int(z in tg[j])
        assert np.allclose(truth[0].sum(0),[int(baseline[rep]['dev_'+pair]) for pair in PAIRS])
        # Choose from the declared grid by the pooled accuracy of both R-containing pairs on dev.
        # First in a tie retains the largest prior weight. Also evaluate every grid point.
        selected=int(np.argmax(truth[:,:,1:].sum((1,2))))
        frozen={}
        for k,alpha in enumerate(GRID):
            y=truth[k]
            pgate=fit_gate(x,y)
            policy={'pre_any':np.argmax(pgate(xe),1)}
            for a in ROLES:
                g=fit_gate(np.column_stack((x,ux[a])),y)
                options=np.array([j for j,p in enumerate(PAIRS) if a in p])
                def choice(z):
                    return options[np.argmax(z[:,options],1)]
                active=choice(g(np.column_stack((xe,ex[a]))))
                policy['active_'+a]=active
                policy['pre_'+a]=choice(pgate(xe))
                # Only remove the path from the first observed values to the final gate.
                # Means are per development set, not obtained from test labels.
                neutral=np.tile(ux[a].mean(0),(len(ev),1))
                policy['masked_'+a]=choice(g(np.column_stack((xe,neutral))))
                if k==0:
                    frozen[a]=active
                    main=[PAIRS.index(canon(r['active_route'])) for r in traces if r['rep']==str(rep) and r['first']==a]
                    assert np.array_equal(main,active)
                policy['frozen_'+a]=frozen[a]
            outputs=test_outputs(alpha)
            stats=dict(rep=rep,alpha=alpha,chosen_on_dev=int(k==selected),
                       **{'dev_'+p:n for p,n in zip(PAIRS,y.sum(0))})
            statistics.append((stats,policy,outputs))
    eg=labels('test',ev)
    for stats,pi,answers in statistics:
        ok=np.vstack([score(answers[:,i],eg) for i in range(3)]).T
        chosen={k:ok[np.arange(len(ev)),v] for k,v in pi.items()}
        summary.append(dict(**stats,reachable=ok.any(1).sum(),**{p:n for p,n in zip(PAIRS,ok.sum(0))},
                            **{k:v.sum() for k,v in chosen.items()}))
        for a in ROLES:
            active='active_'+a
            for ref in ['pre_'+a,'masked_'+a,'frozen_'+a,'pre_any']:
                aa=answers[np.arange(len(ev)),pi[active]]
                bb=answers[np.arange(len(ev)),pi[ref]]
                changes=(pi[active]!=pi[ref])
                fix=chosen[active]&~chosen[ref];harm=~chosen[active]&chosen[ref]
                counters.append(dict(rep=stats['rep'],alpha=stats['alpha'],chosen_on_dev=stats['chosen_on_dev'],
                          first=a,ref=ref,changed=changes.sum(),answer_diff=(~eq(aa,bb)).sum(),
                          active=chosen[active].sum(),comparator=chosen[ref].sum(),fix=fix.sum(),damage=harm.sum()))
    for r in summary:
        i=r['rep']
        if r['alpha']==1.:
            for k in ('pre_S','pre_R','pre_O','active_S','active_R','active_O','pre_any'):
                assert r[k]==int(baseline[i][k])
        if i==0:
            base_table=next(z for z in priors if float(z['B_weight'])==r['alpha'])
            for a in ROLES:
                assert r['frozen_'+a]==int(base_table['active_'+a])
            assert r['reachable']==int(base_table['reachable_any'])
    save('refit.csv',summary);save('refit_contrasts.csv',counters)
    print(*((P/'refit.csv').read_text().splitlines()[:6]),sep='\n')
    print('Dev-chosen rows')
    for r in summary:
        if r['chosen_on_dev']:print(r['rep'],r['alpha'],r['pre_S'],r['active_S'],r['pre_any'],r['active_R'])
    print('Mean-masked first step vs real, main')
    print({k:int(v) if isinstance(v,np.integer) else v for k,v in counters[1].items()})
if __name__=='__main__':do()
