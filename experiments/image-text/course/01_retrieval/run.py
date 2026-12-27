"""Flickr30K closed test. All choices below are made before test encoding."""
import csv, hashlib, json, os, subprocess, sys
from pathlib import Path
from exp5 import experiment
from exp5.cache import model_identity
from exp5.data import load_data
from exp5.io import digest, read_json, write_json, file_hash

ROOT=Path(__file__).resolve().parent
DATA=Path('/workspace/challenge-exp5/repo/data/local/manifests')
REV={'B0':'57c216476eefef5ab752ec549e440a49ae4ae5f3','B1':'e8e487298228002f3d8a82e0cd5c8ea9c567f57f'}
HIST=Path('/workspace/challenge-exp5/repo/runs/S0-val-eval-20261016-145144/metrics.csv')
def cli(*args):
    subprocess.run([sys.executable,'-m','exp5',*map(str,args)],check=True,cwd=ROOT)
def main():
    os.chdir(ROOT)
    images, captions, groups, audit=load_data(DATA,verify_files=True)
    assert audit['standard_protocol'] and len(images)==2014 and len(captions)==10070 and len(groups['val_tune'])==507
    plan={'revisions':REV,'data_sha256':audit['data_sha256'],'historical_S0_val_sha256':file_hash(HIST),
          'runner_sha256':file_hash(__file__),'package':{p.name:file_hash(p) for p in sorted((ROOT/'exp5').glob('*.py'))},
          'primary_rule':'exp5.select using validation only, then exp5.test once',
          'supplemental_F1':'best interior weight on val_tune by T2I R10 then NDCG10 then closest to 0.5 then smaller weight',
          'case_rule':'lowest SHA256 of flickr-closeout-v1/query_id among T2I B1 vs B0 repairs and regressions; one each, third from remaining either class'}
    if Path('plan.json').exists():assert read_json('plan.json')==plan
    else:write_json('plan.json',plan)
    spec=read_json('hardware.json')
    def encode(split,method):
        prefix=method+'-'+split
        if Path(prefix,'metadata.json').exists():return
        if Path(prefix).exists():raise RuntimeError('Partial cache needs review: '+prefix)
        smi=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        free={u.strip():int(m.strip()) for u,m in (line.split(',') for line in smi.splitlines())}
        if free[spec['uuid']]<14000:raise RuntimeError('Insufficient free memory for small batch')
        cli('encode','--data',DATA,'--method',method,'--revision',REV[method],'--split',split,'--device','cuda:0','--dtype','bfloat16','--image-batch','8','--text-batch','32','--out',prefix,*(['--frozen','validation/frozen.json'] if split=='test' else []))
    for m in REV:encode('val',m)
    if not Path('validation/run_record.json').exists():
        cli('select','--data',DATA,'--b0','B0-val','--b1','B1-val','--fusion','--out','validation')
    lock=experiment.load_frozen('validation/frozen.json')
    best=max((r for r in lock['selection'] if r['method']=='F1' and 0<r['weight']<1),
             key=lambda r:(r['hit_recall_at_10'],r['ndcg_at_10'],-abs(.5-r['weight']),-r['weight']))
    extra={'weight':best['weight'],'validation_sha256':digest(lock),'plan_sha256':file_hash('plan.json')}
    if Path('comparison-freeze.json').exists():assert read_json('comparison-freeze.json')==extra
    else:write_json('comparison-freeze.json',extra)
    print('VALIDATION_FROZEN',lock['selected_method'],best['weight'],flush=True)
    for m in REV:encode('test',m)
    if not Path('test/run_record.json').exists():cli('test','--data',DATA,'--b0','B0-test','--b1','B1-test','--frozen','validation/frozen.json','--out','test')
    if lock['selected_method']!='F1' or lock['selected_weight']!=best['weight']:
        if not Path('supplement/comparisons.json').exists():
            caches=experiment.load_pair(DATA,'B0-test','B1-test','test')
            assert all(c[2]['frozen_sha256']==digest(lock) for c in caches)
            out=Path('supplement');out.mkdir(exist_ok=False)
            experiment.export_results(out,caches,experiment.methods(caches,extra['weight']))
    print('EVALUATION_COMPLETE',flush=True)
if __name__=='__main__':main()
