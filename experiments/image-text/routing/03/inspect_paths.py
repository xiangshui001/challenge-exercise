"""Post-hoc readout interventions with frozen routes, scores and other weights."""
from experts import *
from run import save,eq,score,fmt

def supported(r,gold,mask):
    assets=[{r['B'][0][i]} for i in (0,1)]
    if 'R' in mask:
        for i in (0,1):assets[i].add(r['R'][0][i])
    for i,role in enumerate('SO'):
        if role in mask: assets[i].update(j for j,a in enumerate(r[role]) if a>0)
    return any(s in assets[0] and o in assets[1] for s,o in gold)
def table(fname):
    import csv
    with (P/fname).open() as f:return list(csv.DictReader(f))
def run():
    dev=data('dev');devgold=labels('dev',dev)
    rows=data('test');gold=labels('test',rows)
    prepared=[list(blocks(r,g)) for r,g in zip(dev,devgold)]
    w=fit_decoder(prepared,np.arange(len(dev)))
    cache=table('replay.csv')
    traces=table('traces.csv')
    assert [r['key'] for r in rows]==[r['key'] for r in cache]
    pre={a:[t for t in traces if t['rep']=='0' and t['first']==a] for a in ROLES}
    def mat(seq):return np.array([list(map(int,s.split('-'))) for s in seq])
    orig={k:mat([q[k] for q in cache]) for k in ('B','READ',*MASKS)}
    Y={k:score(y,gold) for k,y in orig.items()}
    is_any=lambda vec:np.logical_or.reduce([vec[k] for k in PAIRS])
    any_hit=is_any(Y)
    features=[]
    for i,(r,g) in enumerate(zip(rows,gold)):
        sup2=any(supported(r,g,m) for m in PAIRS)
        sup3=supported(r,g,'SOR')
        assert not sup2 or sup3
        count=len({cache[i][k] for k in PAIRS})
        if any_hit[i]: state='solved_by_some_path'
        elif sup2:state='rank_or_proposal_covers_gold'
        elif sup3:state='needs_all_three_for_support'
        else:state='no_full_pair_support'
        features.append(dict(key=r['key'],image=r['id'],support=state,distinct_pairs=count,
                     fixed_SO_gain=int(Y['SO'][i] and not Y['B'][i]),
                     SO_only_fix=int(Y['SO'][i] and not (Y['B'][i] or Y['S'][i] or Y['O'][i])),
                     raw_R_rescue=int(Y['READ'][i] and not any_hit[i])))
    save('support.csv',features)
    out=[];audit=[];rescue=[]
    missing=Y["READ"]&~any_hit
    for alpha in (1.,.75,.5,.25,0.):
        u=w.copy();u[:6]*=alpha
        outputs={'SO':orig['SO']}
        for mask in ('R','SR','OR','SOR'):
            outputs[mask]=np.array([decode(base(r),{a:r[a] for a in mask},u) for r in rows])
            if alpha==1.:assert np.array_equal(outputs[mask],orig[mask])
        if alpha==0.:assert np.array_equal(outputs['R'],orig['READ'])
        ok={k:score(v,gold) for k,v in outputs.items()}
        z={'B_weight':alpha,'R_diff_from_B':(~eq(outputs['R'],orig['B'])).sum(),
           'R_new_right_vs_B':(ok['R']&~Y['B']).sum(),'R_new_wrong_vs_B':(~ok['R']&Y['B']).sum(),
           'R':ok['R'].sum(),'SO':ok['SO'].sum(),'SR':ok['SR'].sum(),'OR':ok['OR'].sum(),
           'SOR':ok['SOR'].sum(),'reachable_any':is_any(ok).sum(),
           'newly_reachable':(is_any(ok)&~any_hit).sum(),'lost':(~is_any(ok)&any_hit).sum()}
        for a in ROLES:
            for name in ('pre','active'):
                pred=np.array([outputs[canon(t[name+'_route'])][i] for i,t in enumerate(pre[a])])
                normal=mat([t[name+'_answer'] for t in pre[a]])
                if alpha==1.:assert np.array_equal(normal,pred)
                new=score(pred,gold);old=score(normal,gold)
                z[name+'_'+a]=new.sum()
                if name=='active':
                    z['active_'+a+'_fix']=(new&~old).sum()
                    z['active_'+a+'_harm']=(~new&old).sum()
                    z['active_'+a+'_changed']=(~eq(pred,normal)).sum()
        z['absent_READ_cases']=missing.sum()
        z['restored_some_route']=(missing&is_any(ok)).sum()
        z['restored_SR']=(missing&ok['SR']).sum()
        z['restored_OR']=(missing&ok['OR']).sum()
        for a in ROLES:
            z['restored_active_'+a]=sum(int(ok[canon(pre[a][i]['active_route'])][i]) for i in np.flatnonzero(missing))
        for i,r in enumerate(rows):
            if missing[i]:
                route=pre['S'][i]['active_route']
                rescue.append(dict(key=r['key'],image=r['id'],query=cache[i]['query'],alpha=alpha,
                    B=fmt(orig['B'][i]),READ=fmt(orig['READ'][i]),gold='|'.join(fmt(g) for g in sorted(gold[i])),
                    SR=fmt(outputs['SR'][i]),OR=fmt(outputs['OR'][i]),ok_SR=int(ok['SR'][i]),ok_OR=int(ok['OR'][i]),
                    active_route=route,ok_active=int(ok[canon(route)][i])))
            audit.append(dict(key=r['key'],alpha=alpha,**{k:fmt(v[i]) for k,v in outputs.items()},
                             **{'ok_'+k:int(v[i]) for k,v in ok.items()}))
        out.append(z)
    save('read_recovery.csv',rescue)
    save('anchoring.csv',out);save('anchoring_replay.csv',audit)
    from collections import Counter
    print(Counter(x['support'] for x in features))
    print(Counter(x['distinct_pairs'] for x in features))
    print('SO unique fixes vs both single',sum(x['SO_only_fix'] for x in features))
    print('raw READ success when no route works',sum(x['raw_R_rescue'] for x in features))
    print((P/'anchoring.csv').read_text())
if __name__=='__main__':run()
