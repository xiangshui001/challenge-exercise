"""Rebuild the intervention support sets from the exact GQA manifest. No weights."""
from pathlib import Path
import hashlib, sys, csv, json, zipfile, itertools
from query_rules import make_query
from collections import Counter
P=Path(__file__).resolve().parent
SHA="1c027165c02c316d017a1ea115f807fba292b5247f5f22e47e7d5311ceef7a94"
def sets(r,edges):
    q=make_query(r,edges)
    E={z for z in itertools.product(*q['compatible']) if len(set(z))==len(z)}
    paths={(a,b) for a,p,b in r['all_edges'] if a!=b and p==q['preds'][0]}
    if len(edges)==2:
        paths={(a,b,c) for a,b in paths for j,p,c in r['all_edges'] if j==b and p==q['preds'][1] and c not in (a,b)}
    R=paths
    G=set(map(tuple,q['gold']))
    assert E and R and E & R==G and G
    return q,E,R,G
def analyze(raw):
    assert hashlib.sha256(raw).hexdigest()==SHA
    docs=json.loads(raw)
    assert len(docs)==len({d['id'] for d in docs})==368
    out=[]
    for idx,r in enumerate(docs):
        edges=r['edges']
        for k in [1,2]:
            if (k==1 and r.get('held_enrichment')) or (k==2 and len(edges)!=2):continue
            q,E,R,G=sets(r,edges[:k])
            # Exactly the assignments permitted by the two oracle masks.
            e,rn,g=len(E),len(R),len(G)
            d=dict(idx=idx,task='single' if k==1 else 'chain',held=int(q['held']),enriched=int(bool(r.get('held_enrichment'))),duplicate=int(q['duplicate']),n_E=e,n_R=rn,n_G=g,E_forced=int(E==G),R_forced=int(R==G),uniform_E=g/e,uniform_R=g/rn,
                   middle_lex_choices=len({z[1] for z in E}) if k==2 else 0,middle_gold_choices=len({z[1] for z in G}) if k==2 else 0,
                   endpoint_fixed_rivals=int(any(z[0]==w[0] and z[2]==w[2] and z[1]!=w[1] for z in G for w in E-G)) if k==2 else 0)
            out.append(d)
    return out
def summarize(out):
    a=[]
    for name,rows in [('single',[x for x in out if x['task']=='single']),('chain',[x for x in out if x['task']=='chain']),('single_dup',[x for x in out if x['task']=='single' and x['duplicate']]),('held',[x for x in out if x['held']]),('chain_main',[x for x in out if x['task']=='chain' and not x['enriched']])]:
        assert len(rows)=={'single':320,'chain':99,'single_dup':111,'held':56,'chain_main':51}[name]
        vals=Counter((x['E_forced'],x['R_forced']) for x in rows)
        a.append(dict(task=name,n=len(rows),E_singleton=sum(x['n_E']==1 for x in rows),R_singleton=sum(x['n_R']==1 for x in rows),E_forced=sum(x['E_forced'] for x in rows),R_forced=sum(x['R_forced'] for x in rows),both_forced=vals[1,1],E_alone_forced=vals[1,0],R_alone_forced=vals[0,1],neither_forced=vals[0,0],expected_E=sum(x['uniform_E'] for x in rows),expected_R=sum(x['uniform_R'] for x in rows),multiple_gold=sum(x['n_G']>1 for x in rows),middle_competition=sum(x['middle_lex_choices']>x['middle_gold_choices'] for x in rows),endpoints_fixed_competition=sum(x['endpoint_fixed_rivals'] for x in rows)))
    return a
def save(name,rows):
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
if __name__=='__main__':
    if len(sys.argv)>1:
        src=Path(sys.argv[1])
        if src.suffix=='.zip':
            with zipfile.ZipFile(src) as z:
                raw=z.read(next(x for x in z.namelist() if x.endswith('/manifests/test.json')))
        else:raw=src.read_bytes()
        out=analyze(raw)
        save('oracle_rows.csv',out)
    else:
        with (P/'oracle_rows.csv').open() as f:
            out=[{k:v if k=='task' else float(v) if k.startswith('uniform_') else int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    save('oracle_summary.csv',summarize(out))
    print((P/'oracle_summary.csv').read_text())
