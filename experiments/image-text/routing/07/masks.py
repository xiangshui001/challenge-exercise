"""Post hoc readout ceiling. Fixed candidate set and weights, no router trained with the hindsight choices."""
from run import *
NAMES='BRSOG'
def readout(r,ss,w,gw,masks):
    q,cols=view(r,3)
    pool=ss[3].pool
    s,o=np.array(pool).T
    a,b=displayed(q)
    code=(s==a[0]).astype(int)+2*(o==a[1])+4*(s==b[0])+8*(o==b[1])
    code+=np.array([16*cols[0][i]+96*cols[1][j] for i,j in pool])
    weights=w.copy()
    if q['R'][1]>q['B'][1]:weights[:6]=0.
    design=E.design(q,{'R':q['R']},code)
    v=np.stack([design[:,j:k]@weights[j:k] for j,k in [(0,6),(6,12),(12,15),(15,18)]]+
               [G.geom(q['boxes'],s,o)@gw],axis=1)
    outputs=v@masks.T
    order=sorted(range(len(s)),key=lambda k:(tuple(q['boxes'][s[k]]),tuple(q['boxes'][o[k]]),k))
    choices=np.array(order)[np.argmax(outputs[order],axis=0)]
    assert pool[choices[0]]==ss[3].choice
    return [pool[i] for i in choices],outputs

def main():
    rs=rows('test');w,gw,ms,_=train();f=before(rs,gw,ms)['first']
    opts=outcomes(rs,w,gw,f)
    from itertools import combinations
    off=[combo for count in range(5) for combo in combinations(NAMES,count)]
    masks=np.array([[int(l not in combo) for l in NAMES] for combo in off])
    preds=[readout(r,z,w,gw,masks) for r,z in zip(rs,opts)]
    gold=labels('test',rs)
    y=np.array([[s.choice in g for s in state] for state,g in zip(opts,gold)])
    covered=np.array([z[3].covers(g) for z,g in zip(opts,gold)])
    missed=covered&~y.any(1)
    verdicts=np.array([[p in g for p in pred] for (pred,_),g in zip(preds,gold)])
    strict=[];rank=[]
    for r,states,(pred,v),g in zip(rs,opts,preds,gold):
        good=np.array([p in g for p in states[3].pool])
        top_true=v[good].max(axis=0,initial=-np.inf)
        top_false=v[~good].max(axis=0,initial=-np.inf)
        strict.append(top_true>top_false+1.e-9)
        rank.append(int((v[:,0]>top_true[0]+1.e-9).sum()+1) if good.any() else '')
    strict=np.stack(strict)
    assert np.all(~strict|verdicts) and np.array_equal(verdicts[:,0],y[:,3])
    actual=[]
    for j,m in enumerate(masks):
        actual.append(dict(active=''.join(c for t,c in zip(m,NAMES) if t),disabled=''.join(off[j]) or 'none',
            **compare(verdicts[:,j],y[:,3]),strict_total=strict[:,j].sum(),strict_within97=(strict[:,j]&missed).sum()))
    save('fixed_masks',actual)
    log=[]
    for i,r in enumerate(rs):
        winners=np.flatnonzero(strict[i])
        log.append(dict(key=r['key'],covered=int(covered[i]),four_options_ok=int(y[i].any()),
               not_solved_despite_coverage=int(missed[i]),best_full_rank=rank[i],one_off_strict=int(strict[i,1:6].any()),
               any_strict=int(strict[i].any()),fewest_off=len(off[winners[0]]) if len(winners) else '',
               active_examples='|'.join(actual[j]['active'] for j in winners[:5])))
    save('mask_cases',log)
    stats=[]
    for k,subset in [('all',np.ones(len(y),bool)),('in_pool_but_unreachable',missed)]:
        for t in range(5):
            q=strict[:,masks.sum(1)>=5-t].any(1)
            stats.append(dict(subset=k,n=int(subset.sum()),at_most_off=t,strict_count=(subset&q).sum(),
                          union_with_four=(subset&(q|y.any(1))).sum()))
    save('mask_ceiling',stats)
    print('Strict mask coverage in the',missed.sum(),'ranking failures',stats[-1]['strict_count'])
if __name__=='__main__':main()
