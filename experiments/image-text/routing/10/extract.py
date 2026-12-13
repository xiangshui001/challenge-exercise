"""Optional reproduction of minimal chain inputs from the original GPU-V2 archive."""
import sys, zipfile, json, hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
def main(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='025535ceb2c8b25ea89731db37cde496bfcd60fcff63cc047393a6decbd009e3'
    with zipfile.ZipFile(path) as z:
        def read(stem):return json.loads(z.read('GPU-V2-20261209/'+stem+'.json'))
        boxes={x['id']:x['boxes'] for x in read('manifests/test')}
        crops={x['id']:x['top5'] for x in read('run/test_match_crop_adapted')}
        raw=[read('run/test_'+v+'_chain') for v in ['BIND','READ']]
    with (P/'chain.jsonl').open('w') as fp,(P/'chain_gold.jsonl').open('w') as fg:
        for i,(x,y) in enumerate(zip(*raw,strict=True)):
            assert all(x[k]==y[k] for k in ('id','attrs','predicates','names','gold'))
            assert len(boxes[x['id']])==len(crops[x['id']])
            r={k:x[k] for k in ('id','attrs','predicates','names')}
            r.update(key='chain-'+str(i),boxes=boxes[x['id']],
              cols=[[b.index(name)+1 if name in b else 0 for b in crops[x['id']]] for name in x['names']],
              B=[x['prediction'],x['margin']],R=[y['prediction'],y['margin']])
            print(json.dumps(r,separators=(',',':')),file=fp)
            print(json.dumps(dict(key=r['key'],gold=x['gold']),separators=(',',':')),file=fg)
if __name__=='__main__':main(Path(sys.argv[1]))
