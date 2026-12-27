"""Export canonical 4x4 score tables, and verify the archived query/axis matrices."""
from pathlib import Path
import sys,zipfile,json,csv,hashlib
from collections import defaultdict,Counter
P=Path(__file__).resolve().parent
rels=['left of','right of','on','under']
tags=['BIND','READ']
hashes={'run/test_whatsup.json':'0e7f8e0ed0b88ebf119b633ab42424264ef03018d56e6e09866f5f5443613c82','run/test_whatsup_2x2.json':'e46060765e725f4d5730ee56ae3d2aca42a47e0011fc8b058dcd55d94e6a84a9','manifests/external/whatsup.json':'5808bf535310228261b54afeacd72fce94dd13ee779f1a00672db7d66d067d4c'}
def read(z,p):
    b=z.read(next(x for x in z.namelist() if x.endswith('/'+p)))
    assert hashlib.sha256(b).hexdigest()==hashes[p]
    return json.loads(b)
def export(src):
    with zipfile.ZipFile(src) as z:
        w=read(z,'run/test_whatsup.json');pairs=read(z,'run/test_whatsup_2x2.json');m=read(z,'manifests/external/whatsup.json');train=read_train(z)
    assert len({r['image_sha256'] for r in m})==len(m)==len(w)==412
    assert len({r['id'] for r in m})==412
    g=defaultdict(dict);by_id={}
    for r,manifest in zip(w,m):
        assert r['queries']==manifest['queries'] and r['id']==manifest['id']
        a,p,b=r['queries'][0]
        assert r['id']=='_'.join([a.replace(' ','-'),p.replace(' ','_'),b.replace(' ','-')])
        idx={j:t for t,(i,j,k) in enumerate(r['queries']) if i==a and k==b}
        assert set(idx)==set(rels) and p not in g[a,b]
        g[a,b][p]={model:[r[model][idx[j]] for j in rels] for model in tags}
        by_id[r['id']]=(a,p,b)
    assert len(g)==103 and all(set(z)==set(rels) for z in g.values())
    assert len(pairs)==206 and len({i for row in pairs for i in row['ids']})==412
    for row in pairs:
        l,r=[by_id[x] for x in row['ids']]
        a,p,b=l;aa,q,bb=r; assert (a,b)==(aa,bb) and (p,q) in [('left of','right of'),('on','under')]
        for model in tags:
            assert row[model]==[[g[a,b][z][model][rels.index(j)] for j in (p,q)] for z in (p,q)]
    return [dict(subject=a,reference=b,model=k,image_relation=p,**dict(zip(rels,g[a,b][p][k]))) for a,b in sorted(g) for k in tags for p in rels],train
def read_train(z):
    b=z.read(next(x for x in z.namelist() if x.endswith('/manifests/train.json')))
    assert hashlib.sha256(b).hexdigest()=='65a160f01eac18b04ea381e55b63463adea5f4cbfd421dab88b9cc6a416c6782'
    data=json.loads(b);freq=Counter(p for x in data for u,p,v in x['all_edges'])
    return dict(images=len(data),edges=sum(freq.values()),**{p:freq[p] for p in rels})
def save(stem,rows):
    with (P/(stem+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    rows,tr=export(sys.argv[1]);save('scores',rows);save('training_counts',[tr]);print(len(rows),'canonical rows',tr)
