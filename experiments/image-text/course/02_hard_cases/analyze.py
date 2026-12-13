"""Paired ranking and absolute matching audit. All inputs contain IDs, hashes and scores."""
import collections,hashlib,json,math,sys
from pathlib import Path
import numpy as np

def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def select_ref_threshold(values):
    v=np.sort(np.asarray(values).reshape(-1))
    allow=len(v)-(92*len(v)+99)//100
    return float(np.nextafter(v[allow],-np.inf))
def summary(root):
    run=read(root/'run.json');frozen=read(root/'frozen.json')
    assert filehash(root/'frozen.json')==run['freeze_sha256']
    def scores(name,digest):
        path=root/(name+'.jsonl');assert filehash(path)==digest
        rows=[json.loads(l) for l in path.read_bytes().splitlines()]
        assert len(rows)==len({r['id'] for r in rows})==len({r['sha256'] for r in rows})
        return rows
    s2={k:scores(k,v) for k,v in run['scores_sha256'].items()}
    prior={k:scores(k,read(root/(k+'.run.json'))['predictions_sha256']) for k in ['base200','qwen200','base','clip','qwen']}
    datasets={k:prior[k] for k in ('base','clip','qwen')};datasets['sig2']=s2['new_fp32'];datasets['bf16']=s2['new_bf16']
    def ident(r):return r['id'],r['cat'],r['sha256'],r['text_sha256'],r['wrong']
    ids=[ident(r) for r in datasets['sig2']]
    assert len(ids)==150 and all([ident(r) for r in rs]==ids for rs in datasets.values())
    old=s2['old_fp32'];assert len(old)==200 and all([ident(r) for r in prior[n]]==[ident(r) for r in old] for n in ['base200','qwen200'])
    assert not {r['sha256'] for r in old}&{r['sha256'] for r in datasets['sig2']}
    matrix=lambda rs,arm='original':np.asarray([r['scores'][arm] for r in rs],dtype=float)
    native={k:-x['bias']/x['multiplier'] for k,x in [('base',frozen['base_head']),('sig2',frozen['new_head'])]}
    native['qwen']=0.
    calibrated={'sig2':select_ref_threshold(matrix(old)[:,:2]),'base':select_ref_threshold(matrix(prior['base200'])[:,:2]),'qwen':0.}
    assert calibrated['base']==frozen['calibration_cosine']['siglip_base'] and calibrated['sig2']==frozen['calibration_cosine']['siglip2']
    assert int((matrix(prior['qwen200'])[:,:2]>0).sum())==368
    audit=read(root/'audit-codes.json');audit_idx={r['id']:r['judgments'] for r in audit}
    y=matrix(prior['qwen'])[:,2]>0
    assert set(audit_idx)=={r[0] for r,yes in zip(ids,y) if yes}
    cats=np.array([r[1] for r in ids]);parts={cat:np.where(cats==cat)[0] for cat in sorted(set(cats))}
    references=np.array([audit_idx.get(r[0],['','',''])[:2] for r in ids])=='S'
    focus=np.where((cats=='swap_obj') & np.array([audit_idx.get(r[0],['','',''])[2]=='C' for r in ids]))[0]
    unclear=np.where((cats=='swap_obj') & np.array([audit_idx.get(r[0],['','',''])[2]=='U' for r in ids]))[0]
    assert len(focus)==16 and len(unclear)==2 and np.all(y[focus])
    subsets={'all':np.arange(150),**parts,'prior_qwen_yes_42':np.where(y)[0],'swap_yes_18':np.where(y&(cats=='swap_obj'))[0],'conflict16':focus,'unclear2':unclear}
    def wins(a):return a[:,:2]>a[:,2:3]
    rank={k:wins(matrix(v)) for k,v in datasets.items()}
    success={k:val.all(axis=1) for k,val in rank.items()}
    def comparison(first,second,sel,groups):
        v=success[second][sel].astype(int)-success[first][sel]
        fix=int((v==1).sum());loss=int((v==-1).sum());d=fix+loss
        exact=min(1.,2*sum(math.comb(d,i) for i in range(min(fix,loss)+1))/2**d)
        rng=np.random.default_rng(20261124);samples=np.zeros(5000)
        for g in sorted(set(groups)):
            sub=v[groups==g]
            samples+=sub[rng.integers(len(sub),size=(len(samples),len(sub)))].sum(axis=1)
        ci=np.quantile(samples/len(v),[.025,.975]).tolist()
        return dict(repair=fix,regress=loss,both_good=int((success[first][sel]&success[second][sel]).sum()),both_bad=int((~success[first][sel]&~success[second][sel]).sum()),delta=float(v.mean()),ci95=ci,p_exact=exact)
    result={'new_n':150,'old_n':200,'native_cosine':native,'calibrated_cosine':calibrated,'subsets':{},'mismatch':{}}
    for k,sel in subsets.items():
        sub={'n':len(sel),'rank':{},'absolute':{},'paired':comparison('base','sig2',sel,cats[sel])}
        for name,w in rank.items():
            sub['rank'][name]={'both':int(success[name][sel].sum()),'xor':int((w[sel][:,0]!=w[sel][:,1]).sum()),'neither':int((~w[sel].any(axis=1)).sum())}
        for variant,cut in [('native',native),('calibrated',calibrated)]:
            sub['absolute'][variant]={}
            for name,t in cut.items():
                a=matrix(datasets[name])[sel]>t;hm=references[sel]
                sub['absolute'][variant][name]=dict(ref_yes=int(a[:,:2].sum()),ref_n=2*len(sel),foil_yes=int(a[:,2].sum()),foil_no=int((~a[:,2]).sum()),all_three=int((a[:,0]&a[:,1]&~a[:,2]).sum()),audited_ref_yes=int((a[:,:2]&hm).sum()),audited_ref_n=int(hm.sum()))
        result['subsets'][k]=sub
    for name,rs in datasets.items():
        by=[wins(matrix(rs,'wrong'+str(j))) for j in (1,2,3)]
        orig=rank[name];same=(np.stack(by).sum(axis=0)<=1)
        result['mismatch'][name]={'wrong_pass':[int(w.all(axis=1).sum()) for w in by],'original_wrong_pairs':int((~orig).sum()),'repeated_majority':int((same&~orig).sum())}
    result['bf16_paired']=comparison('sig2','bf16',subsets['all'],cats)
    result['old_ref_yes']={k:int((matrix(rs)[:,:2]>calibrated[k]).sum()) for k,rs in [('sig2',old),('base',prior['base200']),('qwen',prior['qwen200'])]}
    return result
if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    print(json.dumps(summary(root),indent=2,ensure_ascii=False,allow_nan=False))
