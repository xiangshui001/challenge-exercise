"""Optional, evaluation only. Build annotation audit files independently of model input."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,itertools,sys,json
P=Path(__file__).resolve().parent
COLORS={'black','blue','brown','gray','green','orange','pink','purple','red','white','yellow'}
def color(tags):
    c=COLORS.intersection(tags)
    return next(iter(c)) if len(c)==1 else None
def build(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()=='025535ceb2c8b25ea89731db37cde496bfcd60fcff63cc047393a6decbd009e3'
    with ZipFile(path) as z:
        manifest={r['id']:r for r in json.loads(z.read('GPU-V2-20261209/manifests/test.json'))}
    with (P/'audit_only.jsonl').open('w') as f:
        for s in ('test','chain'):
            inp=[json.loads(t) for t in (P/(s+'.jsonl')).read_text().splitlines()]
            gold=[json.loads(t) for t in (P/(s+'_gold.jsonl')).read_text().splitlines()]
            for q,g in zip(inp,gold,strict=True):
                m=manifest[q['id']]
                names=m['names'];colors=list(map(color,m['attributes']))
                target=[[i for i,n in enumerate(names) if n==word and (attr is None or colors[i]==attr)]
                        for word,attr in zip(q['names'],q['attrs'],strict=True)]
                edges=set(map(tuple,m['all_edges']))
                positive={z for z in itertools.product(*target) if len(set(z))==len(z)
                      and all((u,p,v) in edges for u,p,v in zip(z,q['predicates'],z[1:]))}
                assert positive==set(map(tuple,g['gold']))
                print(json.dumps(dict(key=q['key'],names=names,colors=colors),separators=(',',':')),file=f)
if __name__=='__main__':build(sys.argv[1])
