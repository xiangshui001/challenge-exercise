"""Independent joins, hard-constraint tests and sensitivity checks."""
from replay import *
def table(name):
    with open(P/(name+'.csv')) as f:return list(csv.DictReader(f))
def verify():
    test={r['id']:r for r in read('ts')}
    qs=table('queries')
    # Enumerate pairs of real annotated edges directly, independently of the set join.
    ref=defaultdict(set)
    for key,row in test.items():
        for (i,p,j),(k,r,t) in itertools.product(row['all_edges'],repeat=2):
            a,b,m,c=(row['names'][h] for h in [i,j,k,t])
            if m==b and len({a,b,c})==3:
                ref[(key,a,p,b,r,c)].add((j,k))
    assert len(qs)==len(ref)==640
    for q in qs:
        pairs=ref[tuple(q[k] for k in ('image','A','r','M','s','C'))]
        assert str(int(any(i==j for i,j in pairs)))==q['supported']
        assert fmt(sorted(set(i for i,j in pairs)))==q['left_ids']
        assert fmt(sorted(set(j for i,j in pairs)))==q['right_ids']
        assert fmt(sorted(set(i for i,j in pairs if i==j)))==q['common']
    assert sum(int(q['supported']) for q in qs)==589
    rep=[q for q in qs if int(q['n_middle'])>=2]
    assert len(rep)==125 and len({q['image'] for q in rep})==42
    assert len([q for q in rep if not int(q['supported'])])==51
    umbrella=next(q for q in qs if tuple(q[k] for k in ('image','A','r','M','s','C'))==('2409472','woman','holding','umbrella','above','man'))
    assert umbrella['left_ids']=='4' and umbrella['right_ids']=='18' and umbrella['common']==''
    for q in table('swap_cases'):
        raw=qs[int(q['key'])]
        mids=list(map(int,raw['left_ids'].split('|')))
        right=list(map(int,raw['right_ids'].split('|')))
        i,j=int(q['swap_1']),int(q['swap_2'])
        assert test[raw['image']]['names'][i]==test[raw['image']]['names'][j]==raw['M']
        right=[{i:j,j:i}.get(a,a) for a in right]
        assert bool(set(mids)&set(right))!=bool(int(q['original_support']))
    # Check the structural gain with a fresh predicate over ordered triples.
    for row in read('legacy'):
        (i,j),(k,t)=row['isolated_pairs']
        g=row['gold']
        if j==k and i!=t and [i,j,t] in g:assert row['prediction'] in g
    preds=table('predictions')
    result=[]
    for signal in ['names','crop']:
        for head in ['specific','pooled']:
            vv=[z for z in preds if z['signal']==signal and z['head']==head]
            assert len(vv)==125
            for tag in ['all_accept','same_top','log_ratio']:
                ctr=Counter()
                for z in vv:
                    present=bool(int(qs[int(z['key'])]['supported']))
                    accept=(tag=='all_accept' or float(z[tag])>0)
                    ctr['tp' if present and accept else 'fp' if accept else 'fn' if present else 'tn']+=1
                tp,fp,fn,tn=[ctr[k] for k in ('tp','fp','fn','tn')]
                assert tp+fn==74 and fp+tn==51
                result.append(dict(signal=signal,head=head,rule=tag,supported_yes=tp,supported_no=fn,
                     unsupported_yes=fp,unsupported_no=tn,correct=tp+tn,balanced=round(.5*(tp/74+tn/51),6)))
    save('decision',result)
    print('Verified 640 query types via annotated edge cross-products, 125 repeated-class types and all swaps.')
if __name__=='__main__':verify()
