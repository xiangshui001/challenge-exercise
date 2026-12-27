"""Post-hoc same-query test. Only the right-to-middle indexing changes."""
from replay import *
def ids(x):return set(map(int,x.split('|'))) if x else set()
def shifts(q,names):
    a,b=ids(q['left_ids']),ids(q['right_ids'])
    ok=bool(a&b)
    for i,j in itertools.combinations([k for k,z in enumerate(names) if z==q['M']],2):
        t={j if m==i else i if m==j else m for m in b}
        if bool(a&t)!=ok:yield i,j
def messages(unaries,rels,x,lookup):
    u,v,w=unaries
    f,g=[np.exp(x@lookup(p)) for p in rels]
    np.fill_diagonal(f,0);np.fill_diagonal(g,0)
    # Split the unary factor evenly across the two incoming messages.
    a=np.sqrt(v)*(u@f);b=np.sqrt(v)*(g@w)
    return a,b
def main():
    tr,dv,ts=read('tr'),read('dv'),read('ts')
    test={r['id']:r for r in ts}
    beta=fit_ranks(dv);pooled,specific=G.fit(tr)
    qs=make_questions(test)
    records=[]
    with open(P/'predictions.csv') as fp:trusted={(int(r['key']),r['signal'],r['head']):float(r['shared']) for r in csv.DictReader(fp)}
    for q in qs:
        if q['n_middle']<2:continue
        r=test[q['image']];n=len(r['boxes']);s,o=np.indices((n,n))
        x=G.geom(r['boxes'],s.ravel(),o.ravel()).reshape(n,n,-1)
        words=q['A'],q['M'],q['C']
        rels=q['r'],q['s']
        for signal in ['names','crop']:
            if signal=='names':
                u=[(np.array(r['names'])==z).astype(float) for z in words]
                u=[z/z.sum() for z in u]
            else:u=[rank_score(r['top5'],z,beta) for z in words]
            for head,lookup in [('specific',specific),('pooled',lambda p:pooled)]:
                a,b=messages(u,rels,x,lookup)
                original=np.log(a@b)
                assert abs(original-trusted[q['key'],signal,head])<1e-8
                for i,j in shifts(q,r['names']):
                    changed=b.copy();changed[[i,j]]=b[[j,i]]
                    assert np.array_equal(np.sort(changed),np.sort(b))
                    altered=np.log(a@changed)
                    pred=compare(original,altered) if q['supported'] else compare(altered,original)
                    records.append(dict(image=q['image'],key=q['key'],original_support=q['supported'],swap_1=i,swap_2=j,
                          signal=signal,head=head,original=round(original,10),rewired=round(altered,10),pair=pred))
    save('swap_cases',records)
    stats=[]
    for sig in ['names','crop']:
        for head in ['specific','pooled']:
            for t in ['all',1,0]:
                ls=[r for r in records if r['signal']==sig and r['head']==head and (t=='all' or r['original_support']==t)]
                groups=defaultdict(list);images=defaultdict(list)
                for r in ls:groups[r['image'],r['key']].append(r['pair'])
                for (im,k),arr in groups.items():images[im].append(np.mean(arr))
                avg=np.array([np.mean(arr) for arr in images.values()])
                loo=(avg.sum()-avg)/(len(avg)-1)
                counts=Counter(r['pair'] for r in ls)
                stats.append(dict(signal=sig,head=head,initial=t,images=len(avg),queries=len(groups),swaps=len(ls),
                    win=counts[1],tie=counts[.5],lose=counts[0],macro=round(np.mean(avg),6),leave_min=round(loo.min(),6),leave_max=round(loo.max(),6)))
    save('swap_summary',stats)
if __name__=='__main__':main()
