"""Collect only completed frozen-test outputs. Examples never affect the chosen system."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
from PIL import Image,ImageOps
from exp5.data import load_data
from exp5.io import read_json,read_jsonl,file_hash,digest
from run import DATA,HIST

def main():
    images,captions,groups,audit=load_data(DATA)
    im={r['image_id']:r for r in images if r['split']=='test'}
    cap={r['caption_id']:r for r in captions if r['split']=='test'}
    assert len(im)==1000 and len(cap)==5000
    selected=read_json('validation/frozen.json')
    test=read_json('test/run_record.json')
    extra=read_json('comparison-freeze.json')
    assert extra['validation_sha256']==test['frozen_sha256']==digest(selected['config'])
    assert selected['config']['data_sha256']==audit['data_sha256']
    assert file_hash('plan.json')==extra['plan_sha256']
    F=Path('supplement' if Path('supplement/comparisons.json').is_file() else 'test')
    payload={};summary={};examples=[];table=[];quartets={}
    def put_json(name,obj):
        payload[name]=(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    for direction in ['t2i','i2t']:
        by={}
        for m in ['B0','B1','F1']:
            loc=F if m=='F1' else Path('test')
            q=read_jsonl(loc/f'{m}.{direction}.queries.jsonl')
            by[m]={r['query_id']:r for r in q}
            assert len(q)==len(by[m])==(5000 if direction=='t2i' else 1000)
            summary[m+'.'+direction]=read_json(loc/f'{m}.{direction}.bootstrap.json')
        for qid,b in by['B0'].items():
            row={'direction':direction,'query_id':qid,'image_group':b['image_id']}
            for m,ranking in by.items():
                v=ranking[qid]
                assert v['image_id']==b['image_id'] and set(v['positive_ranks'])==set(b['positive_ranks'])
                row[m]=' '.join(str(v['positive_ranks'][i]) for i in sorted(v['positive_ranks']))
            table.append(row)
        for base,other in [('B0','B1'),('B0','F1'),('B1','F1')]:
            key=other+'-'+base+'.'+direction
            counter=dict(kept_hit=0,repair=0,regression=0,kept_miss=0)
            for qid,b in by[base].items():
                a=b['hit_recall_at_10'];v=by[other][qid]['hit_recall_at_10']
                counter[{(1,1):'kept_hit',(0,1):'repair',(1,0):'regression',(0,0):'kept_miss'}[a,v]]+=1
            comp=read_json((Path('test') if other=='B1' else F)/'comparisons.json')[key]
            assert (counter['repair'],counter['regression'])==(comp['repairs'],comp['regressions'])
            quartets[key]=dict(**counter,paired=comp['paired_bootstrap'])
        if direction=='t2i':
            changed=sorted((qid for qid,x in by['B0'].items() if x['hit_recall_at_10']!=by['B1'][qid]['hit_recall_at_10']),
                           key=lambda q:hashlib.sha256(('flickr-closeout-v1/'+q).encode()).hexdigest())
            chosen=[]
            for hit in [1,0]:
                group=[q for q in changed if by['B1'][q]['hit_recall_at_10']==hit]
                if group:chosen.append(group[0])
            chosen.extend([q for q in changed if q not in chosen][:3-len(chosen)])
            for q in chosen:
                b=by['B0'][q];c=by['B1'][q];iid=b['image_id']
                fields=dict(query_id=q,caption=cap[q]['text'],change='repair' if c['hit_recall_at_10'] else 'regression',gold=iid,
                            B0_top=b['top_candidates'][0],B1_top=c['top_candidates'][0],
                            ranks={m:list(v[q]['positive_ranks'].values())[0] for m,v in by.items()})
                examples.append(fields)
                for pic in {iid,fields['B0_top'],fields['B1_top']}:
                    source=im[pic];assert file_hash(source['path'])==source['sha256']
                    with Image.open(source['path']) as original:
                        thumb=ImageOps.exif_transpose(original).convert('RGB');thumb.thumbnail((450,340))
                    out=io.BytesIO();thumb.save(out,'JPEG',quality=87);payload['examples/'+pic+'.jpg']=out.getvalue()
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=list(table[0]),lineterminator='\n');w.writeheader();w.writerows(table)
    payload['positive-ranks.csv']=buf.getvalue().encode()
    put_json('test-metrics.json',summary);put_json('paired-changes.json',quartets);put_json('examples/cases.json',examples)
    put_json('protocol.json',{'plan':read_json('plan.json'),'validation':{'freeze_sha256':selected['sha256'],
               'selected_method':selected['config']['selected_method'],'selected_weight':selected['config']['selected_weight'],
               'candidates':selected['config']['selection'],'confirmation':selected['config']['confirmation']},
               'rrf_comparison':extra,'data':{k:audit[k] for k in ['standard_protocol','source','checks','data_sha256']},
               'resources':{s:{k:v for k,v in read_json(s+'/metadata.json')['cost'].items() if k!='cuda_visible_devices'}
                            for s in ['B0-val','B1-val','B0-test','B1-test']},
               'packages':selected['config']['record']['packages']})
    for name,src in [('history-S0-val.csv',HIST),('validation.csv',Path('validation/metrics.csv')),('validation-selection.csv',Path('validation/selection.csv')),('frozen.json',Path('validation/frozen.json')),('comparison-freeze.json',Path('comparison-freeze.json')),('run.py',Path('run.py')),('collect.py',Path('collect.py'))]:payload[name]=src.read_bytes()
    for src in Path('exp5').glob('*.py'):payload['exp5/'+src.name]=src.read_bytes()
    with zipfile.ZipFile('result.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,content in sorted(payload.items()):z.writestr(name,content)
    print('rows',len(table),'cases',len(examples),'result_sha256',file_hash('result.zip'))
if __name__=='__main__':main()
