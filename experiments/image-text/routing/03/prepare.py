"""Optional reconstruction from the original GPU-V2 run. No image or model loading."""
import sys,json,hashlib,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent
def save(z):
    source=Path(z)
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='025535ceb2c8b25ea89731db37cde496bfcd60fcff63cc047393a6decbd009e3'
    with zipfile.ZipFile(source) as archive:
        def read(path):
            return json.loads(archive.read('GPU-V2-20261209/'+path+'.json'))
        for split,b,r in [('dev','val_bind_predictions','val_read_predictions'),('test','test_BIND_single','test_READ_single')]:
            part='val' if split=='dev' else 'test'
            manifest={q['id']:q for q in read('manifests/'+part)}
            crops={q['id']:q for q in read('run/'+part+'_match_crop_adapted')}
            qs=read('run/'+b)
            rs=read('run/'+r)
            rows=[];truth=[]
            for j,(a,t) in enumerate(zip(qs,rs,strict=True)):
                assert all(a[k]==t[k] for k in ('id','names','attrs','predicates','gold'))
                key=a['id'];m=manifest[key];c=crops[key]
                assert m['names']==c['expected'] and len(m['boxes'])==len(c['top5'])
                assert all((item['prediction'] in a['gold'])==item['success'] for item in [a,t])
                row={k:a[k] for k in ('id','names','predicates','attrs')}
                row['key']=split+'-'+str(j)
                row['boxes']=m['boxes']
                row['B']=[a['prediction'],a['margin']]
                row['R']=[t['prediction'],t['margin']]
                # Only the query names are looked up. No true region class goes into the cache.
                for role,word in zip('SO',a['names'],strict=True):
                    row[role]=[(x.index(word)+1 if word in x else 0) for x in c['top5']]
                rows.append(row)
                truth.append(dict(key=row['key'],gold=a['gold']))
            for name,obj in [(split,rows),(split+'_gold',truth)]:
                f=P/(name+'.jsonl')
                f.write_text(''.join(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n' for d in obj))
                print(f.name,len(obj),hashlib.sha256(f.read_bytes()).hexdigest())
if __name__=='__main__':save(sys.argv[1])
