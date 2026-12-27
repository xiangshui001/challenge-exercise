import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from policies import *
from pathlib import Path
import csv,json,hashlib,numpy as np
from scipy.stats import binomtest
P=Path(__file__).resolve().parent
def load(name):
    return [json.loads(t) for t in (P/(name+'.jsonl')).read_text().splitlines()]
def csv_read(name):
    with (P/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (P/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def labels(name,rows):
    lab=load(name+'_gold')
    assert [q['key'] for q in lab]==[q['key'] for q in rows]
    return [{tuple(x) for x in q['gold']} for q in lab]
def check_data():
    for line in (P/'inputs.sha256').read_text().splitlines():
        sha,name=line.split()
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==sha
def compute():
    check_data()
    data={s:load(s) for s in ['dev','test','chain']}
    sets={s:{q['id'] for q in rows} for s,rows in data.items()}
    assert not sets['dev']&(sets['test']|sets['chain'])
    assert [len(sets[k]) for k in ('dev','test','chain')]==[128,320,99]
    assert len(sets['chain']&sets['test'])==51
    pred={}
    for s,rows in data.items():
        for src in SOURCES:
            for mode in MODES:
                pred[s,src,'raw',mode]=[run(q,src,mode) for q in rows]
            if s=='test':
                for fused in ('SR','OR'):
                    for mode in ('ignore','verify','reverse','one_hit'):
                        pred[s,src,fused,mode]=[run(q,src,mode,fused=fused) for q in rows]
    return data,pred
def pretty(x):return '-'.join(map(str,x))
def outcome(p,g):
    return np.array([a.selected in b for a,b in zip(p,g,strict=True)],bool)
def contrast(pred,ref,g):
    now=outcome(pred,g);then=outcome(ref,g)
    changed=sum(a.selected!=b.selected for a,b in zip(pred,ref))
    fix=int((now&~then).sum());harm=int((~now&then).sum())
    return dict(n=len(g),correct=now.sum(),baseline=then.sum(),changed=changed,fix=fix,harm=harm,neutral=changed-fix-harm,
           net=fix-harm,pair_p=round(binomtest(fix,fix+harm).pvalue,7) if fix+harm else 1.)
def assess(data,pred):
    gold={n:labels(n,v) for n,v in data.items()}
    testids={r['id'] for r in data['test']}
    summary=[];decisions=[];strata=[];diffs=[];boot=[];forensics=[]
    for (s,src,kind,mode),v in pred.items():
        g=gold[s];base=pred[s,src,kind,'ignore']
        assert all(a.preliminary==b.selected for a,b in zip(v,base))
        by=dict(split=s,source=src,proposal=kind,mode=mode)
        if mode in ('verify','reverse','one_hit','ignore'):
            assert [p.log for p in v]==[p.log for p in base]
        summary.append(dict(**by,**contrast(v,base,g),inspections=sum(len(p.log) for p in v),
            read_slots=sum(len(p.log)+(1 if kind=='raw' else 2) for p in v),expanded=sum(p.expand for p in v),
            third_proposal=sum(p.selected not in (p.left,p.right) for p in v)))
        if src=='adapted' or mode=='verify':
            for q,t,z in zip(data[s],v,g):
                decisions.append(dict(**by,key=q['key'],image=q['id'],B=pretty(t.left),R=pretty(t.right),
                     prelim=pretty(t.preliminary),chosen=pretty(t.selected),asked=t.letters(),
                     ranks='|'.join(f'{i},{j}' for k,i,j in t.log),kind=t.kind,expanded=int(t.expand),
                     baseline_ok=int(t.preliminary in z),verified_ok=int(t.selected in z),
                     delta=int(t.selected in z)-int(t.preliminary in z)))
        if mode=='verify':
            total=len(g)
            now=outcome(v,g);then=outcome(base,g)
            if s=='test':
                rng=np.random.default_rng(47012)
                delta=(now.astype(int)-then)
                draws=rng.choice(delta,(20000,total)).mean(1)*100.
                l,h=np.quantile(draws,[.025,.975])
                boot.append(dict(**by,delta_pp=round(delta.mean()*100,5),lo=round(l,5),hi=round(h,5)))
            groups={}
            def tag(label,i):groups.setdefault(label,[]).append(i)
            for i,(q,t,z) in enumerate(zip(data[s],v,g)):
                tag('all',i)
                k=sum(a!=b for a,b in zip(t.left,t.right))
                tag('different_'+str(k),i)
                winners=int(t.left in z)+int(t.right in z)
                tag('correct_proposals_'+str(winners),i)
                if s=='chain':tag('overlap' if q['id'] in testids else 'disjoint',i)
                if not t.log:tag('no_check',i);continue
                role,a,b=t.log[0]
                tag('checked_'+roles(len(t.left))[role],i)
                tag('both_missing' if a==b==0 else 'equal_present' if a==b else 'both_ranked' if a*b else 'one_ranked',i)
                if t.kind!='tie':
                    tag('decisive',i)
                    if winners==1:tag('decisive_unique',i)
                if t.selected!=t.preliminary and s=='test' and src=='adapted' and kind=='raw':
                    forensics.append(dict(key=q['key'],image=q['id'],subject=q['names'][0],predicate=q['predicates'][0],object=q['names'][1],
                       B=pretty(t.left),R=pretty(t.right),gap_B=q['B'][1],gap_R=q['R'][1],checked=t.letters(),
                       rank_B=a,rank_R=b,prior=pretty(t.preliminary),after=pretty(t.selected),
                       gold='|'.join(pretty(a) for a in sorted(z)),net=int(t.selected in z)-int(t.preliminary in z)))
            for label,idx in groups.items():
                sub=lambda a:[a[j] for j in idx]
                strata.append(dict(**by,group=label,**contrast(sub(v),sub(base),sub(g))))
        if kind=='raw' and src=='adapted' and mode not in ('verify','ignore'):
            anchor=pred[s,src,kind,'verify']
            diffs.append(dict(**by,**contrast(v,anchor,g)))
    save('summary',summary);save('decisions',decisions);save('strata',strata)
    save('vs_verify',diffs);save('intervals',boot);save('overrides',forensics)
    for x in summary:
        if x['source']=='adapted' and (x['split']=='test' and x['proposal']=='raw' or x['mode']=='verify'):
            print(x['split'],x['proposal'],x['mode'],x['correct'],x['changed'],x['fix'],x['harm'],x['inspections'],x['pair_p'])
    print('alternate sources',[(a['source'],a['correct'],a['fix'],a['harm']) for a in summary if a['split']=='test' and a['mode']=='verify' and a['proposal']=='raw'])
if __name__=='__main__':assess(*compute())
