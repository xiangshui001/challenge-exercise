"""Independent check of metrics and grouped confidence intervals from positive ranks."""
import csv,io,json,sys,zipfile
from collections import Counter
from pathlib import Path
import numpy as np

def verify(path):
    with zipfile.ZipFile(path) as z:
        read=lambda n:json.loads(z.read(n))
        rows=list(csv.DictReader(io.StringIO(z.read('positive-ranks.csv').decode())))
        summary=read('test-metrics.json');change=read('paired-changes.json')
        protocol=read('protocol.json')
    assert len(rows)==6000
    for direction,nq,num_pos in [('t2i',5000,1),('i2t',1000,5)]:
        r=[x for x in rows if x['direction']==direction]
        assert len(r)==len({x['query_id'] for x in r})==nq
        count=Counter(x['image_group'] for x in r)
        assert len(count)==1000 and set(count.values())=={nq//1000}
        ids={g:i for i,g in enumerate(sorted(count))}
        groups=np.array([ids[x['image_group']] for x in r])
        group_scores={};data={}
        marks=['hit_recall_at_'+str(k) for k in (1,5,10)]+['ndcg_at_10']
        for m in ['B0','B1','F1']:
            ranks=np.array([list(map(int,x[m].split())) for x in r])
            assert ranks.shape==(nq,num_pos) and ranks.min()>=1 and ranks.max()<=(1000 if num_pos==1 else 5000)
            vals=np.column_stack([*(ranks.min(axis=1)<=k for k in (1,5,10)),
                                  np.sum(np.where(ranks<=10,1/np.log2(1+ranks),0),axis=1)/np.sum(1/np.log2(np.arange(num_pos)+2))])
            data[m]=vals
            agg=np.zeros((1000,4));np.add.at(agg,groups,vals);group_scores[m]=agg/(nq//1000)
        rng=np.random.default_rng(2026)
        draws=rng.integers(0,1000,(2000,1000))
        for m in group_scores:
            res=summary[m+'.'+direction]
            assert res['groups']==1000 and res['repeats']==2000 and res['group_by']=='image_id'
            def match(s,rec):
                bs=np.concatenate([s[idx].mean(axis=1) for idx in np.array_split(draws,20)])
                bounds=np.quantile(bs,[.025,.975],axis=0)
                for i,name in enumerate(marks):
                    e=rec['metrics'][name];np.testing.assert_allclose([s[:,i].mean(),*bounds[:,i]],[e['estimate'],e['low'],e['high']],rtol=0,atol=2e-12)
            match(group_scores[m],res)
        for base,other in [('B0','B1'),('B0','F1'),('B1','F1')]:
            rec=change[other+'-'+base+'.'+direction]
            a=data[base][:,2].astype(bool);b=data[other][:,2].astype(bool)
            assert [int(v.sum()) for v in [a&b,~a&b,a&~b,~a&~b]]==[rec[k] for k in ('kept_hit','repair','regression','kept_miss')]
            match(group_scores[other]-group_scores[base],rec['paired'])
    assert protocol['rrf_comparison']['validation_sha256']==protocol['validation']['freeze_sha256']
    print('Verified 6000 queries, six metric rows, six paired comparisons, all four displayed metrics and their image-bootstrap intervals.')
if __name__=='__main__':verify(Path(sys.argv[1]))
