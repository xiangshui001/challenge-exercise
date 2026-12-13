"""Reconstruct the input bundle from the two earlier archives, if desired."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json,sys,csv,io
P=Path(__file__).resolve().parent
def build(v2,rev):
    assert hashlib.sha256(Path(v2).read_bytes()).hexdigest()=='025535ceb2c8b25ea89731db37cde496bfcd60fcff63cc047393a6decbd009e3'
    with ZipFile(v2) as z,ZipFile(rev) as v:
        def old(k):return v.read('gqa_revision/'+k).decode()
        def new(k):return json.loads(z.read('GPU-V2-20261209/'+k+'.json'))
        def pairs(k):return tuple(map(int,k.split('-')))
        opts={(q['key'],q['path']):[pairs(q['keep']),pairs(q['erase'])] for q in csv.DictReader(io.StringIO(old('candidates.csv'))) if q['path'] in ('SR','OR')}
        for split in ('dev','test','chain'):
            rows=[json.loads(line) for line in old(split+'.jsonl').splitlines()]
            part='val' if split=='dev' else 'test'
            sources={'adapted':'crop_adapted','native':'crop_native','roi':'roi_native'}
            tables={k:{q['id']:q['top5'] for q in new('run/'+part+'_match_'+name)} for k,name in sources.items()}
            with (P/(split+'.jsonl')).open('w',encoding='utf8') as f:
                for r in rows:
                    q={k:r[k] for k in ('key','id','names','predicates','attrs','B','R')}
                    q['ranks']={}
                    for model,bank in tables.items():
                        rr=bank[q['id']]
                        a=[[row.index(word)+1 if word in row else 0 for row in rr] for word in q['names']]
                        if split!='chain' and model=='adapted':assert a==[r['S'],r['O']]
                        q['ranks'][model]=a
                    if split=='test':
                        q['fused']={k:opts[q['key'],k] for k in ('SR','OR')}
                    print(json.dumps(q,separators=(',',':')),file=f)
            (P/(split+'_gold.jsonl')).write_text(old(split+'_gold.jsonl'))
if __name__=='__main__':build(*sys.argv[1:])
