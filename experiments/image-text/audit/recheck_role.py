"""How often do locally supported middle objects actually compete?"""
import random,sys,zipfile,hashlib,json,csv
from pathlib import Path
from query_rules import HELD
from recheck_oracles import P, SHA, sets, save
DIGESTS={'train':'65a160f01eac18b04ea381e55b63463adea5f4cbfd421dab88b9cc6a416c6782','val':'99bf02c6d2822ca764d3094f2c3a34f094218fd1416d96a3ab27c7a1e410c3da','test':SHA}
def make_rows(src):
    out=[]
    for split in ['train','val','test']:
        with zipfile.ZipFile(src) as z:
            data=z.read(next(k for k in z.namelist() if k.endswith('/manifests/'+split+'.json')))
            assert hashlib.sha256(data).hexdigest()==DIGESTS[split]
        docs=json.loads(data)
        rng=random.Random({'train':3120,'val':3121,'test':3122}[split])
        for i,r in enumerate(docs):
            edges=list(map(tuple,r['all_edges']))
            if split=='test':
                chains=[r['edges']] if len(r['edges'])==2 else []
            else:
                chains=[(a,b) for a in edges for b in edges if a[2]==b[0] and a[0]!=b[2] and a[1]!=b[1] and (a[1],b[1]) not in HELD]
                rng.shuffle(edges);rng.shuffle(chains);chains=chains[:5]
            for j,chain in enumerate(chains):
                q,E,R,G=sets(r,chain)
                left={t[1] for t in sets(r,chain[:1])[-1]}
                right={t[0] for t in sets(r,chain[1:])[-1]}
                both={t[1] for t in G}
                assert both and both <= left & right
                out.append(dict(split=split,idx=i,sub=j,held=int(q['held']),n_middle=len(q['compatible'][1]),n_left=len(left),n_right=len(right),n_union=len(left|right),n_intersection=len(left&right),n_gold_middle=len(both),n_E=len(E),n_R=len(R),n_G=len(G),n_misleading=len((left|right)-both),two_sides=int(len(left)>len(both) and len(right)>len(both))))
    return out
def summarize(rows):
    stats=[]
    for split in ['train','val','test','test_held']:
        selected=[r for r in rows if r['split']==split or (split=='test_held' and r['split']=='test' and r['held'])]
        assert len(selected)=={'train':647,'val':66,'test':99,'test_held':56}[split]
        stats.append(dict(split=split,n=len(selected),images=len({r['idx'] for r in selected}),multi_name=sum(r['n_middle']>1 for r in selected),local_conflict_possible=sum(r['n_union']>1 for r in selected),local_non_solution=sum(r['n_misleading']>0 for r in selected),both_sides_distractors=sum(r['two_sides'] for r in selected),two_ambiguous_one_joint=sum(r['n_left']>1 and r['n_right']>1 and r['n_gold_middle']==1 for r in selected),genuinely_filtered_by_both=sum(r['n_left']>r['n_intersection'] and r['n_right']>r['n_intersection'] for r in selected),multiple_gold_middle=sum(r['n_gold_middle']>1 for r in selected),neither_forced=sum(r['n_E']>r['n_G'] and r['n_R']>r['n_G'] for r in selected)))
    return stats
if __name__=='__main__':
    if len(sys.argv)>1:
        rows=make_rows(Path(sys.argv[1]))
        save('role_rows.csv',rows)
    else:
        with (P/'role_rows.csv').open() as f:rows=[{k:v if k=='split' else int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    save('role_summary.csv',summarize(rows))
    print((P/'role_summary.csv').read_text())
