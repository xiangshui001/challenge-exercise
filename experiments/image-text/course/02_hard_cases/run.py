import hashlib,io,json,math,os,time
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoModel,AutoProcessor

H=Path(__file__).resolve().parent
OLD=Path('/root/m0-followup-20261119')
DIR={'old':Path('/root/challenge-new-controls-20261122-a'),'new':Path('/root/challenge-grounding-confirm-20261122')}
EXPECTED={'old':'bf6b28b65b44d24cac6d6fc6572d110c1c5c6d4c788ab396680f404db814f07b','new':'6eae4adf4a617ad9004eb04cfb0248e8eba42cc678a79e211c228876fdb674db'}
REV='e8e487298228002f3d8a82e0cd5c8ea9c567f57f'
MODEL='google/siglip2-so400m-patch14-384'
SNAP=Path.home()/'.cache/huggingface/hub/models--google--siglip2-so400m-patch14-384/snapshots'/REV
def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(name,content):
    p=H/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(content,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def stamp():return datetime.now(timezone.utc).isoformat()
def rows(k):
    path=DIR[k]/'manifest.private.jsonl'
    assert filehash(path)==EXPECTED[k]==read(DIR[k]/'freeze.json')['manifest_sha256']
    return [json.loads(l) for l in path.read_bytes().splitlines()]
def image(r):
    name=Path(r['img']).name
    for p in [DIR['new']/'images'/name,DIR['old']/'images'/name,OLD/'images'/r['img']]:
        if p.is_file():
            raw=p.read_bytes();assert sha(raw)==r['sha256']
            with Image.open(io.BytesIO(raw)) as im:return im.convert('RGB')
    raise FileNotFoundError(name)
def threshold(ref):
    v=np.sort(np.array(ref,dtype=float).reshape(-1));i=len(v)-(92*len(v)+99)//100
    t=float(np.nextafter(v[i],-np.inf))
    assert (v>t).sum()>=(92*len(v)+99)//100
    return t
def seal_scores(name,items):
    p=H/(name+'.jsonl');tmp=p.with_suffix('.tmp');tmp.write_bytes(b''.join((json.dumps(x,allow_nan=False)+'\n').encode() for x in items));tmp.replace(p)
    return filehash(p)

@torch.inference_mode()
def score(model,proc,items,dtype,check):
    images={};texts={};trunc=0
    opts=dict(padding='max_length',max_length=64,truncation=True,return_tensors='pt')
    def inputs(p):return {k:v.to(device='cuda:0',dtype=dtype) if v.is_floating_point() else v.to('cuda:0') for k,v in p.items()}
    def feature(v):return torch.nn.functional.normalize((v if isinstance(v,torch.Tensor) else v.pooler_output).float(),dim=-1).cpu()
    for offset in range(0,len(items),8):
        batch=items[offset:offset+8]
        arr=feature(model.get_image_features(**inputs(proc(images=[image(r) for r in batch],return_tensors='pt'))))
        images.update(zip((r['img'] for r in batch),arr))
    captions=sorted({t for r in items for t in r['texts']})
    for offset in range(0,len(captions),32):
        batch=captions[offset:offset+32];normalized=[t.lower() for t in batch]
        trunc+=sum(len(t)>64 for t in proc.tokenizer(normalized,truncation=False)['input_ids'])
        arr=feature(model.get_text_features(**inputs(proc(text=normalized,**opts))))
        texts.update(zip(batch,arr))
    out=[];scale=float(model.logit_scale.float().exp().item());bias=float(model.logit_bias.item())
    for r in items:
        mat=torch.stack([texts[t] for t in r['texts']])
        scores=[(mat@images[n]).tolist() for n in [r['img'],*r['wrong']]]
        out.append(dict(id=r['id'],cat=r['cat'],sha256=r['sha256'],text_sha256=[sha(t.encode()) for t in r['texts']],wrong=r['wrong'],scores=dict(zip(['original','wrong1','wrong2','wrong3'],scores))))
    if check:
        for i in [0,len(items)-1]:
            r=items[i];batch=proc(images=[image(r)],text=[t.lower() for t in r['texts']],**opts)
            native=model(**inputs(batch)).logits_per_image.float().cpu().numpy()[0]
            computed=scale*np.asarray(out[i]['scores']['original'])+bias
            np.testing.assert_allclose(native,computed,atol=.004,rtol=.0005)
    return out,dict(multiplier=scale,bias=bias,truncated=trunc)

def main():
    started=time.monotonic();cohorts={k:rows(k) for k in DIR}
    assert len(cohorts['old'])==200 and len(cohorts['new'])==150 and len({r['sha256'] for rs in cohorts.values() for r in rs})==350
    freeze=read('/workspace/challenge-exp5/closeout-20261124-v1/validation/frozen.json')['config']['models']['B1']
    assert freeze['revision']==REV and freeze['model_id']==MODEL
    modelhash=filehash(SNAP/'model.safetensors')
    assert modelhash== '9f4f4a49f908ef0c979bce8ff5a5c0e88882dc6c5dc4304387cbbd152558e2c2'
    pp=OLD/'models/siglip/model.safetensors'
    assert filehash(pp)==read(DIR['old']/'full_siglip.run.json')['model_files']['model.safetensors']
    with safe_open(pp,framework='pt',device='cpu') as f:
        base=dict(multiplier=float(f.get_tensor('logit_scale').float().exp().item()),bias=float(f.get_tensor('logit_bias').item()))
    proc=AutoProcessor.from_pretrained(MODEL,revision=REV,local_files_only=True,use_fast=False)
    opts=dict(revision=REV,local_files_only=True,attn_implementation='sdpa')
    model=AutoModel.from_pretrained(MODEL,torch_dtype=torch.float32,**opts).to('cuda:0').eval()
    assert model.config._commit_hash==REV
    torch.set_num_threads(3);torch.manual_seed(20261124);torch.set_float32_matmul_precision('highest')
    hashes={};meta={}
    old,meta['old_fp32']=score(model,proc,cohorts['old'],torch.float32,True)
    hashes['old_fp32']=seal_scores('old_fp32',old)
    raw=(DIR['old']/'full_siglip.jsonl').read_bytes()
    assert sha(raw)==read(DIR['old']/'full_siglip.run.json')['predictions_sha256']
    baserows=[json.loads(l) for l in raw.splitlines()]
    assert [r['id'] for r in baserows]==[r['id'] for r in old]
    cal={k:threshold([r['scores']['original'][:2] for r in rs]) for k,rs in [('siglip2',old),('siglip_base',baserows)]}
    save('frozen.json',dict(calibration_cosine=cal,target_old_reference_recall=.92,n_old=len(old),old_scores_sha=hashes['old_fp32'],base_old_sha=sha(raw),model=MODEL,revision=REV,weight_sha256=modelhash,base_head=base,new_head=meta['old_fp32'],manifests=EXPECTED,protocol_sha256=filehash(H/'protocol.txt'),run_sha256=filehash(__file__),frozen_utc=stamp()))
    print('Calibration frozen; starting 150 original images',flush=True)
    full,meta['new_fp32']=score(model,proc,cohorts['new'],torch.float32,True)
    hashes['new_fp32']=seal_scores('new_fp32',full)
    del model;torch.cuda.empty_cache()
    model=AutoModel.from_pretrained(MODEL,torch_dtype=torch.bfloat16,**opts).to('cuda:0').eval()
    full,meta['new_bf16']=score(model,proc,cohorts['new'],torch.bfloat16,False)
    hashes['new_bf16']=seal_scores('new_bf16',full)
    save('run.json',dict(scores_sha256=hashes,metadata=meta,freeze_sha256=filehash(H/'frozen.json'),finished_utc=stamp(),seconds=time.monotonic()-started,device=torch.cuda.get_device_name(),packages={p:version(p) for p in ['torch','transformers','numpy','Pillow']},processor=type(proc).__name__,input_size=proc.image_processor.size))
    print('SIGLIP2_HARD_COMPLETE',flush=True)
if __name__=='__main__':main()
