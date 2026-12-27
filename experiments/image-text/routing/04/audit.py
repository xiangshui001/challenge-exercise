from run import *
from scipy.stats import rankdata

def m_auc(score,y):
    m=y.sum();n=len(y)-m
    return fmt((rankdata(score)[y].sum()-m*(m+1)/2)/(m*n))

def budget():
    ledger=[r for r in read('candidates.csv') if r['path']=='SR']
    dec=[r for r in read('decisions.csv') if r['path']=='SR']
    assert [r['key'] for r in ledger]==[r['key'] for r in dec]
    eligible=np.array([r['keep']!=r['erase'] for r in ledger])
    tie=np.array([hashlib.sha256(('revise-'+r['key']).encode()).hexdigest() for r in ledger])[eligible]
    cues=np.array([[float(r['B_gap']),float(r['R_gap']),float(c['logit'])] for r,c in zip(ledger,dec)])[eligible]
    b,r,g=cues.T
    scores=dict(gate=g,margin=r-b,old_weak=-b,new_strong=r)
    rankings={k:np.lexsort((tie,-v)) for k,v in scores.items()}
    plans=[int((s>0).sum()) for s in [g,r-b]]
    # Only after choosing the rankings are the correctness bits used to measure them.
    y=np.array([[int(r['ok_keep']),int(r['ok_erase'])] for r in ledger])[eligible]
    effect=y[:,1]-y[:,0]
    curves=[];summary=[]
    baseline=sum(int(r['ok_keep']) for r in ledger)
    for name,order in rankings.items():
        auc=m_auc(scores[name][effect!=0],effect[effect!=0]>0)
        for k in range(len(effect)+1):
            ch=effect[order[:k]]
            rec=dict(name=name,k=k,correct=baseline+ch.sum(),fix=(ch>0).sum(),harm=(ch<0).sum(),
                     unchanged_score=(ch==0).sum(),net=ch.sum(),random_net=fmt(k*effect.mean()),auc=auc)
            curves.append(rec)
            if k in plans:summary.append(rec)
    write('budgets.csv',curves)
    print('Matched counts')
    for a in summary: print(a['name'],a['k'],a['correct'],a['fix'],a['harm'],a['auc'])
    for name,k in zip(['gate','margin'],plans):
        x=next(q for q in summary if q['name']==name and q['k']==k)
        y=next(q for q in read('results.csv') if q['rep']=='0' and q['path']=='SR' and q['method']==name)
        assert x['correct']==int(y['correct']) and x['fix']==int(y['fix']) and x['harm']==int(y['harm'])
    # Rescaling a model's output keeps its argmax but may change cross-model comparisons.
    out=[]
    for factor in [.5,.75,1,1.25,1.5,2]:
        selected=r*factor>b
        v=effect[selected]
        out.append(dict(read_factor=factor,correct=baseline+v.sum(),changed=len(v),fix=(v>0).sum(),harm=(v<0).sum()))
    write('scale.csv',out)
    print((P/'scale.csv').read_text())
def direct():
    test_ids={r['id'] for r in data('test')}
    train_ids={r['id'] for r in data('dev')}
    probe=data('chain')
    assert len(probe)==len(set(r['id'] for r in probe))==99
    assert not ({r['id'] for r in probe}&train_ids)
    rows=[];details=[]
    for name in ('dev','test','chain'):
        xs=data(name)
        known=np.array([r['id'] in test_ids for r in xs])
        b=array([r['B'][0] for r in xs]);reread=array([r['R'][0] for r in xs])
        more=np.array([r['R'][1]>r['B'][1] for r in xs])
        guess=np.where(more[:,None],reread,b)
        gold=labels(name,xs)
        for i,item in enumerate(xs):
            details.append(dict(split=name,key=item['key'],image=item['id'],in_320=int(known[i]),switch=int(more[i]),
                 B=pair(b[i]),R=pair(reread[i]),ok_B=int(tuple(b[i]) in gold[i]),ok_R=int(tuple(reread[i]) in gold[i]),
                 ok_margin=int(tuple(guess[i]) in gold[i])))
        groups={name:np.ones(len(xs),bool)}
        if name=='chain':groups.update(chain_overlap=known,chain_disjoint=~known)
        for n,m in groups.items():
            g=[a for a,u in zip(gold,m) if u]
            for method,a in [('READ',reread),('margin',guess)]:
                rows.append(dict(sample=n,n=len(g),method=method,**compare(a[m],b[m],g)))
    write('direct.csv',rows);write('direct_cases.csv',details)
    print((P/'direct.csv').read_text())

def provenance():
    # Decompose edits by whether removing the BIND term actually adopts READ's raw proposal.
    out=[];items=[]
    for path in ('SR','OR','R','SOR'):
        opts=[q for q in read('candidates.csv') if q['path']==path]
        choices=[q for q in read('decisions.csv') if q['path']==path]
        for method in ('erase','margin','gate'):
            changed=[]
            for v,d in zip(opts,choices,strict=True):
                assert v['key']==d['key']
                answer=v[d[method]]
                if v['keep']==answer:continue
                kind='originals_agree' if v['B']==v['raw_R'] else ('adopt_READ' if answer==v['raw_R'] else 'other')
                delta=int(d['ok_'+method])-int(d['ok_keep'])
                item=dict(key=v['key'],image=v['image'],path=path,method=method,kind=kind,
                          subject=v['subject'],relation=v['relation'],object=v['object'],B=v['B'],READ=v['raw_R'],
                          keep=v['keep'],revised=answer,gold=v['gold'],net=delta)
                items.append(item);changed.append(item)
            for k in ('originals_agree','adopt_READ','other'):
                picked=[q for q in changed if q['kind']==k]
                out.append(dict(path=path,method=method,kind=k,changed=len(picked),
                      fix=sum(t['net']==1 for t in picked),harm=sum(t['net']==-1 for t in picked),
                      neutral=sum(t['net']==0 for t in picked)))
    write('provenance.csv',out);write('edits.csv',items)
if __name__=="__main__":budget();direct();provenance()
