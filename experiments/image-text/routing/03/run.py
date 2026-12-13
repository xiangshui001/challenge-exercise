from experts import *
import csv
from scipy.stats import binomtest

def save(name,rows):
    with (P/name).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def eq(a,b):
    return np.all(a==b,axis=-1)

def permute_control(rows,first,gates,rep,n=2000):
    """Disrupt only gate feedback. Keep original observations for the decoder."""
    rng=np.random.default_rng(9182+rep*73+ROLES.index(first))
    x=np.vstack([init_features(base(r)) for r in rows])
    h=np.vstack([feedback(base(r),first,r[first]) for r in rows])
    m=gates[first]
    dim=x.shape[1]
    initial=np.clip((x-m.mean[:dim])/m.std[:dim],-4,4)@m.weights[:dim]+m.prior
    extra=np.clip((h-m.mean[dim:])/m.std[dim:],-4,4)@m.weights[dim:]
    j,k=[i for i,p in enumerate(PAIRS) if first in p]
    order=np.vstack([rng.permutation(len(rows)) for _ in range(n)])
    delta=(initial[:,j]-initial[:,k])[None,:]+(extra[:,j]-extra[:,k])[order]
    return np.where(delta>=0,j,k)

def predict(rows,weights,gates,dev_y,rep):
    fixed=choose(dev_y.mean(0))
    result=[]
    for r in rows:
        record={'best_fixed':play(r,weights,gates,'fixed',fixed=fixed),
                'pre_any':play(r,weights,gates,'pre')}
        for first in ROLES:
            for mode in ('pre','active'):
                record[mode+'_'+first]=play(r,weights,gates,mode,first)
        result.append(record)
    # For the intervention we replay a large number of second-action decisions.
    perm={a:permute_control(rows,a,gates,rep) for a in ROLES}
    return result,perm

def replay(rows,w,pred):
    """Offline counterfactuals, never given to the policy. No access to labels."""
    possible={m:[] for m in ('B','READ',*MASKS)}
    for n,r in enumerate(rows):
        b=base(r)
        possible['B'].append(tuple(b['B'][0]))
        possible['READ'].append(tuple(r['R'][0]))
        for mask in MASKS:
            ans=decode(b,{k:r[k] for k in mask},w)
            assert ans==decode(b,{k:r[k] for k in mask[::-1]},w)
            possible[mask].append(ans)
        for records,_ in pred:
            for route,ans in records[n].values():
                assert possible[canon(route)][-1]==ans
    return {k:np.asarray(a) for k,a in possible.items()}

def score(a,gold):
    return np.array([tuple(p) in g for p,g in zip(a,gold,strict=True)])

def fmt(pair):
    return '-'.join(map(str,pair))

def report(rows,pred,possible,dev_gains):
    # All real test predictions and counterfactuals have been created before reading test truth.
    gold=labels('test',rows)
    c={k:score(v,gold) for k,v in possible.items()}
    correct=np.stack([c[k] for k in PAIRS],axis=-1)
    fixed=[]
    for name,y in c.items():
        fixed.append(dict(mask=name,n=len(y),correct=y.sum(),fix_vs_B=(y&~c['B']).sum(),
                          harm_vs_B=(~y&c['B']).sum()))
    save('fixed.csv',fixed)
    traces=[];summ=[];stats=[];feedback_rows=[];paired=[]
    ledger=[]
    for i,r in enumerate(rows):
        ledger.append(dict(key=r['key'],image=r['id'],query=' '.join([r['names'][0],r['predicates'][0],r['names'][1]]),
                   **{k:fmt(v[i]) for k,v in possible.items()},**{'ok_'+k:int(v[i]) for k,v in c.items()}))
    save('replay.csv',ledger)
    for rep,(batch,perm) in enumerate(pred):
        actions={name:np.array([row[name][0] for row in batch]) for name in batch[0]}
        masks={k:np.array([canon(route) for route in a]) for k,a in actions.items()}
        answers={k:np.array([row[k][1] for row in batch]) for k in batch[0]}
        hit={k:score(v,gold) for k,v in answers.items()}
        summ.append(dict(rep=rep,**{'dev_'+k:int(dev_gains[rep][j]) for j,k in enumerate(PAIRS)},
                         fixed_choice=actions['best_fixed'][0],**{k:int(v.sum()) for k,v in hit.items()},
                         reachable_any=int(correct.any(1).sum()),unreachable=int((~correct.any(1)).sum())))
        for first in ROLES:
            active='active_'+first;pre='pre_'+first
            alternatives=[p for p in PAIRS if first in p]
            p,q=alternatives
            either=c[p]|c[q];unique=c[p]^c[q];neither=~either
            changed=masks[active]!=masks[pre]
            predchange=~eq(answers[active],answers[pre])
            fix=hit[active]&~hit[pre];harm=~hit[active]&hit[pre]
            assert np.array_equal(fix|harm,changed&unique)
            assert np.all(changed|~predchange)
            assert np.all(either|~hit[active])
            for ref in (pre,'pre_any','best_fixed'):
                rep_fix=hit[active]&~hit[ref];rep_harm=~hit[active]&hit[ref]
                paired.append(dict(rep=rep,first=first,vs=ref,correct=hit[active].sum(),comparator=hit[ref].sum(),
                              fixes=rep_fix.sum(),damage=rep_harm.sum(),net=int(rep_fix.sum())-int(rep_harm.sum())))
            stat=dict(rep=rep,first=first,p=p,q=q,pre_p=(masks[pre]==p).sum(),active_p=(masks[active]==p).sum(),
                      both_ok=(c[p]&c[q]).sum(),only_p=(c[p]&~c[q]).sum(),only_q=(c[q]&~c[p]).sum(),
                      both_fail=neither.sum(),one_ok=unique.sum(),any_ok=either.sum(),
                      pre_ok=hit[pre].sum(),active_ok=hit[active].sum(),changed_route=changed.sum(),
                      changed_answer=predchange.sum(),fix=fix.sum(),damage=harm.sum(),net=int(fix.sum())-int(harm.sum()),
                      equal_answer_swaps=(changed&~predchange).sum(),still_wrong_swaps=(predchange&neither).sum(),
                      still_right_swaps=(predchange&c[p]&c[q]).sum())
            stats.append(stat)
            ids=np.array([PAIRS.index(k) for k in masks[active]])
            perturbed=perm[first]
            randomized=correct[np.arange(len(rows))[None,:],perturbed].sum(1)
            feedback_rows.append(dict(rep=rep,first=first,active=hit[active].sum(),shuffled_mean=round(randomized.mean(),3),
                  q025=np.quantile(randomized,.025),q975=np.quantile(randomized,.975),
                  mean_route_changes=round(np.sum(perturbed!=ids,axis=1).mean(),4)))
            for i,r in enumerate(rows):
                traces.append(dict(rep=rep,first=first,key=r['key'],image=r['id'],pre_route=actions[pre][i],
                     active_route=actions[active][i],after_first=fmt(possible[first][i]),after_first_ok=int(c[first][i]),
                     pre_answer=fmt(answers[pre][i]),active_answer=fmt(answers[active][i]),pre_ok=int(hit[pre][i]),
                     active_ok=int(hit[active][i]),only_one_ok=int(unique[i]),
                     changed_route=int(changed[i]),changed_answer=int(predchange[i]),net=int(fix[i])-int(harm[i]),
                     pre_any=actions['pre_any'][i],pre_any_ok=int(hit['pre_any'][i])))
            if rep==0 and first=='S':
                delta=fix.astype(int)-harm.astype(int)
                rng=np.random.default_rng(443)
                boot=rng.choice(delta,(20000,len(delta)),replace=True).mean(1)*100
                n=int(fix.sum()+harm.sum())
                exact=binomtest(int(fix.sum()),n,.5).pvalue if n else 1.
                main=dict(delta_pp=round(100*delta.mean(),5),low_pp=round(np.quantile(boot,.025),5),
                          high_pp=round(np.quantile(boot,.975),5),mcnemar_exact_two_sided=round(exact,6))
                save('uncertainty.csv',[main])
    save('traces.csv',traces);save('summary.csv',summ)
    save('branches.csv',stats);save('shuffled.csv',feedback_rows);save('paired.csv',paired)
    print('Main result',main)
    print('Fixed paths',[(r['mask'],int(r['correct'])) for r in fixed])
    print((P/'summary.csv').read_text())
    print(*((P/'branches.csv').read_text().splitlines()[:4]),sep='\n')
    print(*((P/'shuffled.csv').read_text().splitlines()[:4]),sep='\n')

def main():
    tr=data('dev');ev=data('test')
    gold=labels('dev',tr)
    assert len({r['id'] for r in tr})==128 and len(tr)==393
    assert len({r['id'] for r in ev})==len(ev)==320
    assert not {r['id'] for r in tr}&{r['id'] for r in ev}
    prepared=[list(blocks(r,g)) for r,g in zip(tr,gold)]
    weights=fit_decoder(prepared,np.arange(len(tr)))
    weights.flags.writeable=False
    predictions=[];dev_gains=[]
    for rep in range(5):
        gates,y=train(tr,gold,prepared,rep)
        predictions.append(predict(ev,weights,gates,y,rep))
        dev_gains.append(y.sum(0))
    possible=replay(ev,weights,predictions)
    report(ev,predictions,possible,dev_gains)
if __name__=='__main__':main()
