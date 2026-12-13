"""Optional build of a separate, minimal longer-query margin replay."""
from pathlib import Path
import sys, json, zipfile, hashlib
P=Path(__file__).resolve().parent
if __name__=='__main__':
    p=Path(sys.argv[1])
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='025535ceb2c8b25ea89731db37cde496bfcd60fcff63cc047393a6decbd009e3'
    with zipfile.ZipFile(p) as z:
        b,r=[json.loads(z.read(f'GPU-V2-20261209/run/test_{m}_chain.json')) for m in ('BIND','READ')]
    with (P/'chain.jsonl').open('w') as f,(P/'chain_gold.jsonl').open('w') as g:
        for i,(u,v) in enumerate(zip(b,r,strict=True)):
            assert all(u[k]==v[k] for k in ('id','names','attrs','predicates','gold'))
            assert all((q['prediction'] in u['gold'])==q['success'] for q in (u,v))
            row={k:u[k] for k in ['id','names','attrs','predicates']}
            row.update(key='chain-'+str(i),B=[u['prediction'],u['margin']],R=[v['prediction'],v['margin']])
            print(json.dumps(row,separators=(',',':')),file=f)
            print(json.dumps(dict(key=row['key'],gold=u['gold']),separators=(',',':')),file=g)
